#include "session.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cmath>

namespace basalt::models::dory2 {

namespace {
wg::Format format(const Matrix& m) {
    return m.fmt == Storage::Nvfp4 ? wg::Format::Nvfp4 :
           m.fmt == Storage::Mxfp8 ? wg::Format::Mxfp8 : wg::Format::Bf16;
}
}

void Session::product(const Matrix& m, const float* x, float* y, int rows, wg::Epilogue epi) {
    wg::Call c;
    c.fmt = format(m);
    c.epi = epi;
    c.K = m.k;
    c.m[0] = {m.w, m.rows, m.scale, y, m.rows};
    wg::pack(x, m.k, m.k, rows, s_.act, stream_);
    wg::gemm(c, s_.act, rows, s_.gemm, stream_);
}

// All the projections read the same normalized rows. Pack them once, then take
// up to three matrices with a common weight format per launch.
void Session::project(const Layer& w, const float* x, int rows) {
    const Projections& a = s_.proj;
    const Matrix* weights[] = {&w.q, &w.k, &w.v, &w.z, &w.a, &w.b};
    float* outputs[] = {a.q, a.k, a.v, a.z, a.a, a.b};
    const int count = w.z.w ? 6 : 3;
    wg::pack(x, kWidth, kWidth, rows, s_.act, stream_);
    for (int i = 0; i < count; ++i) {
        if (!weights[i]) continue;
        wg::Call c;
        c.fmt = format(*weights[i]);
        c.K = kWidth;
        c.n = 0;
        for (int j = i; j < count && c.n < wg::kMaxMatrices; ++j) {
            if (!weights[j] || format(*weights[j]) != c.fmt) continue;
            const auto& m = *weights[j];
            c.m[c.n++] = {m.w, m.rows, m.scale, outputs[j], m.rows};
            weights[j] = nullptr;
        }
        wg::gemm(c, s_.act, rows, s_.gemm, stream_);
    }
}

// The loop budget and progress are constant for the lifetime of this model. Compute the
// modulation vectors once, independent of token position and prompt chunking.
model::Result Session::prepare_conditions() {
    const auto& w = m_.weights;
    auto* params = s_.conditions;
    auto* hist = recurrent_;
    const auto linear = [&](const Matrix& a, const float* x, float* dst) {
        product(a, x, dst, 1);
        kernels::add_inplace(dst, a.bias, a.rows, stream_);
        return dst;
    };
    float* cond = s_.normalized;
    const auto capture = [&](const Matrix& a) {
        float* dst = params;
        params += a.rows;
        return linear(a, cond, dst);
    };
    std::array<std::array<float, 2 * kCond>, kMaxLoops> features{};
    for (int loop = 0; loop < m_.loops; ++loop) {
        auto& f = features[loop];
        for (int j = 0; j < kCond / 2; ++j) {
            const float freq = std::exp(-std::log(100.f) * j / (kCond / 2));
            const auto encode = [&](int offset, float value) {
                const float angle = freq * (100.f * value);
                f[offset + j] = std::cos(angle);
                f[offset + kCond / 2 + j] = std::sin(angle);
            };
            encode(0, float(loop + 1) / m_.loops);
            encode(kCond, float(m_.loops) / kMaxLoops);
        }
    }
    int last = -1, n = 0;
    visits(m_.loops, [&](int p, int loop) {
        const Layer& l = w.layers[p];
        Visit& visit = visits_[n++];
        if (kPattern[p] == 'G') {
            visit.delta = l.delta;
            visit.delta.history = hist;
            visit.delta.state = hist + kHistory;
            hist += kHistory + kState;
        }
        if (loop < 0) return;
        if (last != loop) {
            last = loop;
            cudaMemcpyAsync(s_.input, features[loop].data(), 2 * kCond * sizeof(float), cudaMemcpyHostToDevice, stream_);
            linear(w.cond_up, s_.input, s_.hidden);
            kernels::silu_inplace(s_.hidden, kCond, stream_);
            linear(w.cond_down, s_.hidden, cond);
            seam_[loop] = {capture(w.gamma), capture(w.beta), capture(w.gate), capture(w.mix)};
        }
        visit.mod = {capture(l.gamma), capture(l.beta), capture(l.gate), capture(l.adapter_gate)};
    });
    return sync();
}

void Session::layer(int p, const Visit& visit, int rows, int64_t cells) {
    kernels::PdlScope pdl(true, true);
    const auto& w = m_.weights.layers[p];
    auto& s = s_;
    const auto st = stream_;
    float *x = s.normalized, *y = s.result;
    kernels::rms_norm_rows(s.x, w.norm, x, rows, kWidth, kEps, st);
    if (visit.mod.adapter) {
        modulate(x, visit.mod, nullptr, rows, st);
        product(w.down, x, s.hidden, rows);
        gate_adapter(s.hidden, visit.mod.adapter, rows, st);
        product(w.up, s.hidden, x, rows, wg::Epilogue::Add);
    }
    if (kPattern[p] == 'M') {
        product(w.expand, x, s.hidden, rows);
        relu_squared(s.hidden, rows, st);
    } else {
        Projections a = s.proj;
        project(w, x, rows);
        if (kPattern[p] == 'G') {
            a.lda = w.a.rows;
            a.ldb = w.b.rows;
            delta(visit.delta, a, s.filtered, s.hidden, rows, st);
        } else {
            const auto* pos = s.io + kRows;
            cache_kv(a.k, a.v, visit.kc, visit.vc, pos, rows, st);
            kernels::GqaWindowSeg seg;
            seg.k_cache = visit.kc;
            seg.v_cache = visit.vc;
            seg.T = rows;
            seg.hi = rows;
            seg.pos_dev = pos;
            seg.window = seg.cap = m_.context();
            seg.causal = true;
            kernels::gqa_window_attn_segs(a.q, kHeads, kKvHeads, kHeadDim, &seg, 1, s.attention, cells, s.hidden, st);
        }
    }
    if (visit.mod.gate) {
        product(w.out, s.hidden, y, rows);
        residual(s.x, y, visit.mod.gate, rows, st);
    } else {
        product(w.out, s.hidden, s.x, rows, wg::Epilogue::Add);
    }
}

void Session::forward(int rows, int64_t cells, bool head) {
    auto& s = s_;
    const auto& w = m_.weights;
    const auto st = stream_;
    const int count = rows * kWidth;
    const auto copy = [&](float* to, const float* from) {
        cudaMemcpyAsync(to, from, count * sizeof(float), cudaMemcpyDeviceToDevice, st);
    };
    embed(w.embedding, s.io, s.x, rows, st);
    int n = 0;
    for (int p = 0; p < kInput; ++p) layer(p, visits_[n++], rows, cells);
    copy(s.input, s.x);
    copy(s.state, s.x);
    for (int loop = 0; loop < m_.loops; ++loop) {
        const Modulation& seam = seam_[loop];
        copy(s.loop_input, s.state);
        kernels::add_inplace(s.loop_input, s.input, count, st);
        if (loop) {
            kernels::rms_norm_rows(s.loop_input, w.entry_norm, s.x, rows, kWidth, kEps, st);
            modulate(s.x, seam, s.input, rows, st);
        } else {
            copy(s.x, s.loop_input);
        }
        for (int p = kInput; p < kTail; ++p) layer(p, visits_[n++], rows, cells);
        product(w.transition, s.loop_input, s.result, rows);
        update(s.state, s.x, s.result, w.transition.bias, w.alpha, seam.gate, loop == 0, rows, st);
    }
    copy(s.x, s.state);
    for (int p = kTail; p < kLayers; ++p) layer(p, visits_[n++], rows, cells);
    if (head) {
        kernels::rms_norm_rows(s.x + (rows - 1) * kWidth, w.norm, s.normalized, 1, kWidth, kEps, st);
        product(w.head, s.normalized, s.logits, 1);
    }
}

}  // namespace basalt::models::dory2

#include "session.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"

#include <algorithm>
#include <array>

namespace basalt::models::dory2 {
namespace {

void gemm_workspace(wg::Workspace& ws) {
    for (const auto fmt : {wg::Format::Bf16, wg::Format::Nvfp4, wg::Format::Mxfp8}) {
        const auto need = [&](const wg::Call& c) {
            size_t p = 0, t = 0;
            wg::workspace_need(c, p, t);
            ws.partial_floats = std::max(ws.partial_floats, p);
            ws.tickets_n = std::max(ws.tickets_n, t);
        };
        const auto pad = [fmt](int rows) {
            return fmt == wg::Format::Nvfp4 ? (rows + 127) / 128 * 128 : rows;
        };
        const auto single = [&](int k, int rows) {
            wg::Call c;
            c.fmt = fmt;
            c.K = k;
            c.m[0].rows = pad(rows);
            need(c);
        };
        // Memory planning runs before the pack's individual matrix formats are known.
        // Cover every same-format group the attention projections can form.
        const auto groups = [&](std::initializer_list<int> widths) {
            for (unsigned mask = 1; mask < (1u << widths.size()); ++mask) {
                wg::Call c;
                c.K = kWidth;
                c.fmt = fmt;
                c.n = 0;
                unsigned bit = 1;
                for (int n : widths) {
                    if (mask & bit) c.m[c.n++].rows = pad(n);
                    if (c.n == wg::kMaxMatrices) break;
                    bit <<= 1;
                }
                need(c);
            }
        };
        groups({kWidth, kKv, kKv});
        groups({kQ, kK, kV, kWidth, kValueHeads, kSteps * kValueHeads});
        for (int rows : {kCond, kWidth, kFeed, kVocab}) single(kWidth, rows);
        single(kCond * 2, kCond);
        single(kCond, kCond);
        single(kCond, kWidth);
        single(kFeed, kWidth);
    }
}

}  // namespace

size_t Workspace::layout(uint8_t* base, int64_t ctx, int loops) {
    size_t at = 0;
    const auto take = [&](size_t n) -> void* {
        const size_t off = at;
        at += (n + 255) & ~size_t(255);
        return base ? base + off : nullptr;
    };
    const auto floats = [&](size_t n) { return static_cast<float*>(take(n * sizeof(float))); };
    const auto block = [&](int width) { return floats(kRows * width); };
    io = static_cast<int32_t*>(take((kRows + 1) * sizeof(int32_t)));
    history = static_cast<int32_t*>(take(ctx * sizeof(int32_t)));
    pick = static_cast<int32_t*>(take(sizeof(int32_t)));
    x = block(kWidth);
    input = block(kWidth);
    state = block(kWidth);
    loop_input = block(kWidth);
    normalized = block(kWidth);
    result = block(kWidth);
    hidden = block(kFeed);
    filtered = block(kChannels);
    proj.q = block(kWidth);
    proj.k = block(kK);
    proj.v = block(kV);
    proj.z = block(kWidth);
    proj.a = block(128);
    proj.b = block(384);
    attention = floats(kernels::gqa_decode_scratch_floats(ctx, kRows, kHeads, kHeadDim));
    logits = floats(kVocab);
    lp = floats(kernels::row_logprobs_scratch_floats(1, kVocab) + kernels::kLogprobStride);
    conditions = floats(Footprint(loops).conditioned * (3 * kWidth + kCond) + loops * (4 * kWidth));
    act = take(wg::act_bytes(kFeed));
    gemm_workspace(gemm);
    gemm.partial = floats(gemm.partial_floats);
    gemm.tickets = static_cast<int32_t*>(take(gemm.tickets_n * sizeof(int32_t)));
    return at;
}

size_t workspace_bytes(int64_t ctx, int loops) {
    // Leave room for the grammar mask, two logit biases and the captured decode graphs.
    return Workspace{}.layout(nullptr, ctx, loops) + 2 * kVocab * sizeof(float) + kVocab / 8 + (32u << 20);
}

Session::~Session() {
    if (stream_) cudaStreamSynchronize(stream_);
    graphs_.clear();
    for (void* p : buffers_) cudaFree(p);
    if (stream_) cudaStreamDestroy(stream_);
}

model::Result Session::init() {
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess)
        return failure("creating the session stream failed");
    wg::plan_device(m_.device);
    const size_t bytes = s_.layout(nullptr, m_.context(), m_.loops);
    bool ok = true;
    auto* base = static_cast<uint8_t*>(core::device_take(buffers_, bytes, ok));
    recurrent_ = static_cast<float*>(core::device_take(buffers_, running_bytes(), ok));
    auto* kv = static_cast<uint16_t*>(core::device_take(buffers_, cells_bytes(m_.context()), ok));
    if (!ok) return failure("out of GPU memory for the session");
    s_.layout(base, m_.context(), m_.loops);
    if (cudaMemsetAsync(s_.gemm.tickets, 0, s_.gemm.tickets_n * 4, stream_) != cudaSuccess)
        return failure("initializing matrix workspace failed");
    visits(m_.loops, [&](int p, int) {
        Visit& v = visits_.emplace_back();
        if (kPattern[p] == 'A') {
            v.kc = kv;
            v.vc = kv + m_.context() * kKv;
            kv += m_.context() * kKv * 2;
        }
    });
    draws_.init(kVocab, [this](size_t n) {
        bool good = true;
        return core::device_take(buffers_, n, good);
    });
    return prepare_conditions();
}

model::Result Session::sync() {
    const auto launch = cudaGetLastError();
    const auto wait = cudaStreamSynchronize(stream_);
    if (launch != cudaSuccess || wait != cudaSuccess) {
        pos_ = -1;
        return failure(cudaGetErrorString(launch != cudaSuccess ? launch : wait));
    }
    return {};
}

// Decode graphs read the position from the device. Bound their attention grid by the next power of two.
model::Result Session::run(const int32_t* tokens, int rows, int64_t pos, bool head) {
    have_logits_ = false;
    if (!tokens || rows < 1 || rows > kRows || pos < 0 || pos > m_.context() - rows)
        return failure("invalid input range");
    if (pos != 0 && pos != pos_) return failure("restore the checkpoint before continuing from another position");
    std::array<int32_t, kRows + 1> io{};
    for (int r = 0; r < rows; ++r) {
        if (tokens[r] < 0 || tokens[r] >= kVocab) return failure("token outside vocabulary");
        io[r] = tokens[r];
    }
    io[kRows] = static_cast<int32_t>(pos);
    pos_ = -1;
    if (!pos && cudaMemsetAsync(recurrent_, 0, running_bytes(), stream_) != cudaSuccess)
        return failure("clearing recurrent state failed");
    if (cudaMemcpyAsync(s_.io, io.data(), sizeof(io), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return failure("staging token ids failed");
    int64_t cells = 1024;
    while (cells < pos + rows) cells *= 2;
    cells = std::min(cells, m_.context());
    // Only the position and token ids change between full prompt chunks. A negative
    // key keeps these graphs separate from the one-row graphs that run the head.
    if (head || rows == kRows) {
        auto [it, first] = graphs_.try_emplace(head ? cells : -cells);
        auto& graph = it->second;
        if (first) {
            forward(rows, cells, head);
        } else {
            std::string err;
            if (!graph.valid()) {
                if (!graph.begin(stream_, err)) return failure(err);
                forward(rows, cells, head);
                if (!graph.end(stream_, err)) return failure(err);
            }
            if (!graph.launch(stream_, err)) return failure(err);
        }
    } else {
        forward(rows, cells, false);
    }
    pos_ = pos + rows;
    return {};
}

model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_images || !r.tokens || r.n_tokens < 0 || r.pos < 0 || r.pos > m_.context() - r.n_tokens)
        return failure("expected a text prompt within the context");
    for (int at = 0; at < r.n_tokens;) {
        const int rows = std::min(kRows, r.n_tokens - at);
        if (auto ret = run(r.tokens + at, rows, r.pos + at, false); !ret.ok()) return ret;
        if (auto ret = sync(); !ret.ok()) return ret;
        at += rows;
        if (r.progress) r.progress(at);
        if (r.stop && r.stop()) break;
    }
    return {};
}

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens != 1 || r.history_len < 0 || r.history_len > m_.context()) return failure("expected one decode row");
    if (auto ret = run(r.tokens, 1, r.pos, true); !ret.ok()) return ret;
    sampling_ = r.sampling ? *r.sampling : kernels::SamplerParams{};
    if (!r.sampling) {
        sampling_.greedy = true;
        sampling_.temperature = 0.f;
    }
    sampling_.logit_bias = draws_.bias();
    history_len_ = r.history ? r.history_len : 0;
    if (history_len_ && cudaMemcpyAsync(s_.history, r.history, history_len_ * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_) != cudaSuccess) return failure("staging history failed");
    int32_t pick = -1;
    if (r.next_token || r.row_tokens) {
        kernels::sample_tokens(s_.logits, 1, kVocab, history_len_ ? s_.history : nullptr, history_len_, sampling_, s_.pick, stream_);
        if (cudaMemcpyAsync(&pick, s_.pick, sizeof(pick), cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
            return failure("copying the selected token failed");
    }
    if (r.logits && cudaMemcpyAsync(r.logits, s_.logits, kVocab * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream_) != cudaSuccess) return failure("copying logits failed");
    if (auto ret = sync(); !ret.ok()) return ret;
    have_logits_ = true;
    if (r.next_token) *r.next_token = pick;
    if (r.row_tokens) *r.row_tokens = pick;
    return {};
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string err;
    if (!draws_.set_bias(bias, stream_, err)) return failure(err);
    return {};
}

model::Result Session::resample_row(int row, const uint32_t* mask, const float* bias, int32_t& token) {
    if (row != 0 || !have_logits_) return failure("no logits for this row");
    std::string err;
    if (!draws_.redraw(head(), row, sampling_, mask, bias, false, s_.pick, &token, err)) return failure(err);
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (row != 0 || !have_logits_ || !out) return failure("no logits for this row");
    if (cudaMemcpy(out, s_.logits, kVocab * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return failure("copying logits failed");
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 || n != 1 || !have_logits_) return failure("no logits for this row");
    float* tmp = s_.lp + kernels::row_logprobs_scratch_floats(1, kVocab);
    if (draws_.logprobs(head(), 0, 1, picks, top, s_.lp, tmp, s_.pick, out) != core::HeadDraws::Logprobs::ok)
        return failure("scoring the row failed");
    return {};
}

std::string Session::info_words() const {
    return "kv=fp16 gpu_weight_bytes=" + std::to_string(m_.weight_bytes) +
           " host_weight_bytes=0 host_embedding_bytes=0 loops=" + std::to_string(m_.loops);
}

}  // namespace basalt::models::dory2

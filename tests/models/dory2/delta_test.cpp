// Dory2's convolution, three delta updates and grouped gated norm vs a serial double reference.
// Include nonzero initial state, padded gate projections and a split inside the convolution history.
#include "models/dory2/kernels.hpp"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using namespace basalt::models::dory2;

void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("CUDA: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Buffer {
    std::vector<float> data;
    float* gpu = nullptr;
    Buffer(int n, std::mt19937& rng, float scale = 0.5f) : data(n) {
        for (auto& value : data) value = std::uniform_real_distribution<float>(-scale, scale)(rng);
        check(cudaMalloc(&gpu, data.size() * sizeof(float)));
        upload();
    }
    void upload() const { check(cudaMemcpy(gpu, data.data(), data.size() * sizeof(float), cudaMemcpyHostToDevice)); }
    std::vector<float> read() const {
        std::vector<float> v(data.size());
        check(cudaMemcpy(v.data(), gpu, data.size() * sizeof(float), cudaMemcpyDeviceToHost));
        return v;
    }
    ~Buffer() { cudaFree(gpu); }
};

double sigmoid(double u) { return 1 / (1 + std::exp(-u)); }
double silu(double u) { return u * sigmoid(u); }

bool close(const char* name, const std::vector<float>& y, const std::vector<double>& ref, double bound) {
    double worst = 0, peak = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        if (!std::isfinite(y[i]) || !std::isfinite(ref[i])) return false;
        worst = std::max(worst, std::abs(y[i] - ref[i]));
        peak = std::max(peak, std::abs(ref[i]));
    }
    std::printf(" %s max abs %.6g relative to peak %.6g", name, worst, peak ? worst / peak : worst);
    return worst <= bound;
}

bool transforms(int rows) {
    std::mt19937 rng(483);
    const int n = rows * kWidth;
    Buffer x(n, rng), y(n, rng), s(n, rng), gamma(kWidth, rng), beta(kWidth, rng), mix(kWidth, rng), gate(kWidth, rng);
    Modulation m{gamma.gpu, beta.gpu, gate.gpu, mix.gpu};
    std::vector<double> ref(n);
    std::printf("%d rows", rows);
    for (bool first : {true, false}) {
        s.upload();
        update(s.gpu, x.gpu, y.gpu, beta.gpu, gamma.gpu, gate.gpu, first, rows, nullptr);
        for (int i = 0; i < n; ++i) {
            const int j = i % kWidth;
            const double rate = sigmoid(double(y.data[i]) + beta.data[j]) * std::log1p(std::exp(double(gamma.data[j])));
            ref[i] = s.data[i] + (double(first) + gate.data[j]) * rate * (double(x.data[i]) - s.data[i]);
        }
        if (!close("transition", s.read(), ref, 1e-6)) return false;
    }
    for (bool seam : {false, true}) {
        x.upload();
        modulate(x.gpu, m, seam ? y.gpu : nullptr, rows, nullptr);
        for (int i = 0; i < n; ++i) {
            const int j = i % kWidth;
            ref[i] = (1. + gamma.data[j]) * x.data[i] + beta.data[j];
            if (seam) ref[i] += double(mix.data[j]) * y.data[i];
        }
        if (!close("modulation", x.read(), ref, 1e-6)) return false;
    }
    x.upload();
    residual(x.gpu, y.gpu, gate.gpu, rows, nullptr);
    for (int i = 0; i < n; ++i) ref[i] = x.data[i] + (1. + gate.data[i % kWidth]) * y.data[i];
    if (!close("residual", x.read(), ref, 1e-6)) return false;
    Buffer a(rows * kCond, rng), h(rows * kFeed, rng);
    gate_adapter(a.gpu, gate.gpu, rows, nullptr);
    relu_squared(h.gpu, rows, nullptr);
    ref.resize(a.data.size());
    for (size_t i = 0; i < ref.size(); ++i) ref[i] = double(a.data[i]) * gate.data[i % kCond];
    if (!close("adapter", a.read(), ref, 1e-7)) return false;
    ref.resize(h.data.size());
    for (size_t i = 0; i < ref.size(); ++i) ref[i] = std::pow(std::max(0., double(h.data[i])), 2);
    if (!close("relu2", h.read(), ref, 1e-7)) return false;
    std::printf("\n");
    return true;
}

bool lookup_and_cache() {
    constexpr int rows = 7, pos = 3;
    std::mt19937 rng(591);
    Buffer x(rows * kWidth, rng), k(rows * kKv, rng), v(rows * kKv, rng);
    const int32_t ids[rows] = {pos, 6, 1, 2, 4, 1, 0};
    std::vector<uint16_t> table(x.data.size());
    for (size_t i = 0; i < table.size(); ++i) table[i] = __bfloat16_as_ushort(__float2bfloat16_rn(x.data[i]));
    int32_t* tokens = nullptr;
    uint16_t* device = nullptr;
    check(cudaMalloc(&tokens, sizeof(ids)));
    check(cudaMalloc(&device, table.size() * sizeof(uint16_t)));
    check(cudaMemcpy(tokens, ids, sizeof(ids), cudaMemcpyHostToDevice));
    check(cudaMemcpy(device, table.data(), table.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    embed(device, tokens, x.gpu, rows, nullptr);
    const auto output = x.read();
    bool ok = true;
    for (int i = 0; i < rows * kWidth; ++i)
        ok &= output[i] == __bfloat162float(__ushort_as_bfloat16(table[ids[i / kWidth] * kWidth + i % kWidth]));
    constexpr int stride = (pos + rows) * kKv;
    static_assert(2 * stride <= rows * kWidth);
    check(cudaMemset(device, 0, table.size() * sizeof(uint16_t)));
    cache_kv(k.gpu, v.gpu, device, device + stride, tokens, rows, nullptr);
    check(cudaMemcpy(table.data(), device, table.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    for (int i = 0; i < stride; ++i) {
        const int j = i - pos * kKv;
        ok &= table[i] == (j < 0 ? 0 : __half_as_ushort(__float2half(k.data[j])));
        ok &= table[stride + i] == (j < 0 ? 0 : __half_as_ushort(__float2half(v.data[j])));
    }
    check(cudaFree(device));
    check(cudaFree(tokens));
    std::printf("embedding and KV offset %s\n", ok ? "exact" : "FAIL");
    return ok;
}

bool run(int rows, int lda, int ldb) {
    std::mt19937 rng(112);
    Buffer conv(kChannels * kTaps, rng), log_a(kValueHeads, rng), dt(kValueHeads, rng), norm(kWidth, rng, 1);
    Buffer history(kHistory, rng), state(kState, rng, .05f);
    Buffer q(rows * kQ, rng), k(rows * kK, rng), v(rows * kV, rng), z(rows * kWidth, rng);
    Buffer a(rows * lda, rng), b(rows * ldb, rng), filtered(rows * kChannels, rng), out(rows * kWidth, rng);
    Delta d{conv.gpu, log_a.gpu, dt.gpu, norm.gpu, history.gpu, state.gpu};
    const auto invoke = [&](int off, int n) {
        Projections p{q.gpu + off * kQ, k.gpu + off * kK, v.gpu + off * kV, z.gpu + off * kWidth,
                      a.gpu + off * lda, b.gpu + off * ldb, lda, ldb};
        delta(d, p, filtered.gpu, out.gpu + off * kWidth, n, nullptr);
    };
    invoke(0, rows);
    auto y = out.read(), s = state.read(), h = history.read();
    if (rows > 2) {
        a.upload();
        b.upload();
        state.upload();
        history.upload();
        invoke(0, 2);
        invoke(2, rows - 2);
        if (out.read() != y || state.read() != s || history.read() != h) {
            std::printf("split and whole reads differ\n");
            return false;
        }
    }

    std::vector<double> ref(y.size()), carry(state.data.begin(), state.data.end());
    std::vector<double> samples(history.data.begin(), history.data.end());
    for (int t = 0; t < rows; ++t) {
        samples.insert(samples.end(), v.data.begin() + t * kV, v.data.begin() + (t + 1) * kV);
        samples.insert(samples.end(), k.data.begin() + t * kK, k.data.begin() + (t + 1) * kK);
        samples.insert(samples.end(), q.data.begin() + t * kQ, q.data.begin() + (t + 1) * kQ);
        std::vector<double> f(kChannels);
        for (int i = 0; i < kChannels; ++i) {
            for (int j = 0; j < kTaps; ++j)
                f[i] += samples[(t + j) * kChannels + i] * conv.data[i * kTaps + j];
            f[i] = silu(f[i]);
        }
        for (int i = kV; i < kChannels; i += kKey) {
            double ss = 1.e-6;
            for (int j = i; j < i + kKey; ++j) ss += f[j] * f[j];
            for (int j = i; j < i + kKey; ++j) f[j] /= std::sqrt(ss);
        }
        double* r = ref.data() + t * kWidth;
        for (int head = 0; head < kValueHeads; ++head) {
            const int group = head / (kValueHeads / kGroups);
            const double decay = std::exp(-std::exp(double(log_a.data[head])) *
                                          std::log1p(std::exp(double(a.data[t * lda + head]) + dt.data[head])));
            for (int i = head * kValue; i < (head + 1) * kValue; ++i) {
                auto* cell = carry.data() + i * kKey;
                for (int j = 0; j < kKey; ++j) cell[j] *= decay;
                for (int step = 0; step < kSteps; ++step) {
                    const double* key = f.data() + kV + (step * kGroups + group) * kKey;
                    double diff = f[step * kWidth + i];
                    for (int j = 0; j < kKey; ++j) diff -= key[j] * cell[j];
                    diff *= sigmoid(b.data[t * ldb + step * kValueHeads + head]);
                    for (int j = 0; j < kKey; ++j) cell[j] += key[j] * diff;
                }
                for (int j = 0; j < kKey; ++j) r[i] += f[kV + kK + group * kKey + j] * cell[j];
                r[i] *= silu(z.data[t * kWidth + i]) / std::sqrt(double(kKey));
            }
        }
        const int span = kWidth / kGroups;
        for (int i = 0; i < kWidth; i += span) {
            double ss = 0;
            for (int j = i; j < i + span; ++j) ss += r[j] * r[j];
            for (int j = i; j < i + span; ++j) r[j] *= norm.data[j] / std::sqrt(ss / span + kEps);
        }
    }
    std::printf("%d rows", rows);
    const std::vector<double> history_end(samples.end() - kHistory, samples.end());
    const bool ok = close("output", y, ref, 2e-5) && close("state", s, carry, 2e-6) && close("history", h, history_end, 0);
    std::printf("\n");
    return ok;
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    return lookup_and_cache() && transforms(1) && transforms(64) && run(1, 96, 288) && run(7, 128, 288) &&
                   run(64, 96, 384) ? 0 : 1;
}

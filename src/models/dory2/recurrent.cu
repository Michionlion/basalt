// Three gated delta updates per token. Decay once and read the state only after the last update.
#include "kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::models::dory2 {
namespace {

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ float softplus(float x) { return fmaxf(x, 0.f) + log1pf(expf(-fabsf(x))); }
__device__ float sum(float v) {
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) v += __shfl_xor_sync(0xffffffff, v, j);
    return v;
}

// A warp owns a group of 64 channels, so it can normalize each key and query in registers. The
// serial time axis also lets it move the three delayed samples without a separate history commit.
__device__ void filter(Delta d, Projections x, float* out, int rows) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    const float* src = i < kV ? x.v + i : i < kV + kK ? x.k + (i - kV) : x.q + (i - kV - kK);
    const int stride = i < kV ? kV : i < kV + kK ? kK : kQ;
    float2* hist = reinterpret_cast<float2*>(d.history + i);
    float2 a = hist[0], b = hist[kChannels / 2], c = hist[kChannels];
    const float4 left = reinterpret_cast<const float4*>(d.conv)[i], right = reinterpret_cast<const float4*>(d.conv)[i + 1];
    for (int t = 0; t < rows; ++t) {
        const float2 e = *reinterpret_cast<const float2*>(src + t * stride);
        float u = a.x * left.x + b.x * left.y + c.x * left.z + e.x * left.w;
        float v = a.y * right.x + b.y * right.y + c.y * right.z + e.y * right.w;
        u *= sigmoid(u);
        v *= sigmoid(v);
        if (i >= kV) {
            const float inv = rsqrtf(sum(u * u + v * v) + 1.e-6f);
            u *= inv;
            v *= inv;
        }
        *reinterpret_cast<float2*>(out + t * kChannels + i) = {u, v};
        a = b;
        b = c;
        c = e;
    }
    hist[0] = a;
    hist[kChannels / 2] = b;
    hist[kChannels] = c;
}

__device__ void gates(Delta d, Projections x) {
    const int head = threadIdx.x, t = blockIdx.x;
    float* a = x.a + t * x.lda + head;
    *a = expf(-expf(d.log_a[head]) * softplus(*a + d.dt[head]));
#pragma unroll
    for (int j = 0; j < kSteps; ++j) {
        float* b = x.b + t * x.ldb + j * kValueHeads + head;
        *b = sigmoid(*b);
    }
}

__device__ void advance(Delta d, Projections x, const float* filtered, float* out, int rows) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = (threadIdx.x % 32) * 2, h = i / kValue;
    const int key = (h / (kValueHeads / kGroups)) * kKey + lane;
    float2* cell = reinterpret_cast<float2*>(d.state + i * kKey + lane);
    float2 s = *cell;
    for (int t = 0; t < rows; ++t) {
        const float* f = filtered + t * kChannels;
        const float decay = x.a[t * x.lda + h];
        s.x *= decay;
        s.y *= decay;
#pragma unroll
        for (int j = 0; j < kSteps; ++j) {
            const float2 k = *reinterpret_cast<const float2*>(f + kV + j * kQ + key);
            const float beta = x.b[t * x.ldb + j * kValueHeads + h];
            const float delta = beta * (f[j * kWidth + i] - sum(s.x * k.x + s.y * k.y));
            s.x += k.x * delta;
            s.y += k.y * delta;
        }
        const float2 q = *reinterpret_cast<const float2*>(f + kV + kK + key);
        const float y = sum(s.x * q.x + s.y * q.y) * 0.125f;
        if (lane == 0) {
            const float z = x.z[t * kWidth + i];
            out[t * kWidth + i] = y * (z * sigmoid(z));
        }
    }
    *cell = s;
}

__device__ void normalize(const float* norm, float* y) {
    constexpr int group = kWidth / kGroups;
    const int i = threadIdx.x, j = (blockIdx.x % kGroups) * group + i;
    float* row = y + blockIdx.x * group;
    const float u = row[i];
    __shared__ float squares[group / 32];
    const float sq = sum(u * u);
    if (i % 32 == 0) squares[i / 32] = sq;
    __syncthreads();
    const float total = sum(i % 32 < group / 32 ? squares[i % 32] : 0.f);
    row[i] = u * rsqrtf(total / group + kEps) * norm[j];
}

__global__ void filter_kernel(Delta d, Projections x, float* f, int rows) { filter(d, x, f, rows); }
__global__ void gates_kernel(Delta d, Projections x) { gates(d, x); }
__global__ void advance_kernel(Delta d, Projections x, const float* f, float* y, int rows) { advance(d, x, f, y, rows); }
__global__ void normalize_kernel(const float* norm, float* y) { normalize(norm, y); }

constexpr int kThreads = 128;

__device__ int index() { return blockIdx.x * blockDim.x + threadIdx.x; }

__global__ void embed_kernel(const __nv_bfloat16* table, const int32_t* tokens, float* x) {
    const int i = index();
    x[i] = __bfloat162float(table[tokens[i / kWidth] * kWidth + i % kWidth]);
}

__global__ void cache_kernel(const float* k, const float* v, __half* kc, __half* vc, const int32_t* pos) {
    const int i = index(), j = *pos * kKv + i;
    kc[j] = __float2half(k[i]);
    vc[j] = __float2half(v[i]);
}

__global__ void relu_kernel(float* x) {
    const int i = index();
    const float u = fmaxf(x[i], 0.f);
    x[i] = u * u;
}

__global__ void modulate_kernel(float* x, Modulation m, const float* input) {
    const int i = index(), j = i % kWidth;
    float y = x[i] * (1.f + m.gamma[j]) + m.beta[j];
    if (input) y += input[i] * m.adapter[j];
    x[i] = y;
}

__global__ void adapter_kernel(float* x, const float* gate) {
    const int i = index();
    x[i] *= gate[i % kCond];
}

__global__ void residual_kernel(float* x, const float* y, const float* gate) {
    const int i = index();
    x[i] += (1.f + gate[i % kWidth]) * y[i];
}

__global__ void update_kernel(float* state, const float* x, const float* proj, const float* bias,
                              const float* raw, const float* gate, bool first) {
    const int i = index(), j = i % kWidth;
    const float beta = sigmoid(proj[i] + bias[j]) * softplus(raw[j]);
    const float next = state[i] + beta * (x[i] - state[i]);
    state[i] += (gate[j] + float(first)) * (next - state[i]);
}

}  // namespace

void delta(const Delta& d, const Projections& x, float* filtered, float* out, int rows, void* stream) {
    auto st = static_cast<cudaStream_t>(stream);
    filter_kernel<<<kChannels / 2 / kThreads, kThreads, 0, st>>>(d, x, filtered, rows);
    gates_kernel<<<rows, kValueHeads, 0, st>>>(d, x);
    advance_kernel<<<kWidth * 32 / kThreads, kThreads, 0, st>>>(d, x, filtered, out, rows);
    normalize_kernel<<<kGroups * rows, kWidth / kGroups, 0, st>>>(d.norm, out);
}

void embed(const uint16_t* table, const int32_t* tokens, float* x, int rows, void* stream) {
    embed_kernel<<<rows * kWidth / kThreads, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(table), tokens, x);
}

void cache_kv(const float* k, const float* v, uint16_t* kc, uint16_t* vc, const int32_t* pos, int rows, void* stream) {
    cache_kernel<<<rows * kKv / kThreads, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        k, v, reinterpret_cast<__half*>(kc), reinterpret_cast<__half*>(vc), pos);
}

void relu_squared(float* x, int rows, void* stream) {
    relu_kernel<<<rows * kFeed / kThreads, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(x);
}

void modulate(float* x, const Modulation& m, const float* input, int rows, void* stream) {
    modulate_kernel<<<rows * kWidth / kThreads, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(x, m, input);
}

void gate_adapter(float* x, const float* gate, int rows, void* stream) {
    adapter_kernel<<<rows * kCond / kThreads, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(x, gate);
}

void residual(float* x, const float* y, const float* gate, int rows, void* stream) {
    residual_kernel<<<rows * kWidth / kThreads, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(x, y, gate);
}

void update(float* state, const float* x, const float* projection, const float* bias, const float* raw,
            const float* gate, bool first, int rows, void* stream) {
    update_kernel<<<rows * kWidth / kThreads, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        state, x, projection, bias, raw, gate, first);
}

}  // namespace basalt::models::dory2

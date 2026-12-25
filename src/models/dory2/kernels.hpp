#pragma once

#include "geometry.hpp"

#include <cstdint>

namespace basalt::models::dory2 {

struct Delta {
    const float* conv = nullptr;
    const float* log_a = nullptr;
    const float* dt = nullptr;
    const float* norm = nullptr;
    float* history = nullptr;  // [3, channels], oldest first
    float* state = nullptr;    // [value head, value coordinate, key coordinate]
};

struct Projections {
    float *q = nullptr, *k = nullptr, *v = nullptr, *z = nullptr;
    float *a = nullptr, *b = nullptr;
    int lda = kValueHeads, ldb = kSteps * kValueHeads;
};

struct Modulation {
    float *gamma = nullptr, *beta = nullptr, *gate = nullptr, *adapter = nullptr;
};

void delta(const Delta& d, const Projections& x, float* filtered, float* out, int rows, void* stream);
void embed(const uint16_t* table, const int32_t* tokens, float* x, int rows, void* stream);
void cache_kv(const float* k, const float* v, uint16_t* kc, uint16_t* vc, const int32_t* pos, int rows, void* stream);
void relu_squared(float* x, int rows, void* stream);
void modulate(float* x, const Modulation& m, const float* input, int rows, void* stream);
void gate_adapter(float* x, const float* gate, int rows, void* stream);
void residual(float* x, const float* y, const float* gate, int rows, void* stream);
void update(float* state, const float* x, const float* projection, const float* bias, const float* raw,
            const float* gate, bool first, int rows, void* stream);

}  // namespace basalt::models::dory2

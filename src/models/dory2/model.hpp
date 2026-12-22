#pragma once

#include "basalt/model/adapter.hpp"
#include "kernels.hpp"

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::dory2 {

using Sessions = std::vector<std::unique_ptr<model::ModelSession>>;
inline model::Result failure(const std::string& why) { return {model::Status::Error, "dory2: " + why}; }

inline model::ModelDesc description() {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = kLayers;
    d.n_embd = kWidth;
    d.n_vocab = kVocab;
    d.context_length = kContext;
    return d;
}

enum class Storage { Bf16 = 30, Nvfp4 = 45, Mxfp8 = 47 };

struct Matrix {
    const uint8_t* w = nullptr;
    const float *scale = nullptr, *bias = nullptr;
    int k = 0, rows = 0;
    Storage fmt = Storage::Bf16;
};

struct Layer {
    const float* norm = nullptr;
    Matrix gamma, beta, gate, adapter_gate, down, up;
    Matrix q, k, v, z, a, b, out, expand;
    Delta delta;
};

struct Weights {
    const uint16_t* embedding = nullptr;
    const float *norm = nullptr, *entry_norm = nullptr, *alpha = nullptr;
    Matrix head, cond_up, cond_down, gamma, beta, gate, mix, transition;
    std::array<Layer, kLayers> layers;
};

struct Footprint {
    int attention = 0, recurrent = 0, conditioned = 0;
    explicit Footprint(int loops);
    size_t recurrent_bytes() const { return size_t(recurrent) * (kHistory + kState) * sizeof(float); }
    size_t bytes_per_token() const { return size_t(attention) * kKv * sizeof(uint16_t) * 2; }
};

class Model final : public model::LoadedModel {
public:
    ~Model() override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads, Sessions& sessions) override;
    model::Result attach(const model::LoadRequest&, Sessions& sessions) override;

    Weights weights;
    size_t weight_bytes = 0;
    int loops = kDefaultLoops;
    int device = 0;

private:
    model::ModelDesc desc_ = description();
    int64_t ctx_ = 0;
    void* memory_ = nullptr;
};

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out);

}  // namespace basalt::models::dory2

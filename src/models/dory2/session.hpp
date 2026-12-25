#pragma once

#include "basalt/core/graph.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "model.hpp"

#include <map>

namespace basalt::models::dory2 {

namespace wg = kernels::wgemm;

constexpr int kRows = wg::kRows;

struct Visit {
    Modulation mod;
    Delta delta;
    uint16_t *kc = nullptr, *vc = nullptr;
};

struct Workspace {
    int32_t *io = nullptr, *history = nullptr, *pick = nullptr;
    float *x = nullptr, *input = nullptr, *state = nullptr, *loop_input = nullptr;
    float *normalized = nullptr, *result = nullptr, *hidden = nullptr, *filtered = nullptr, *attention = nullptr;
    float *logits = nullptr, *lp = nullptr, *conditions = nullptr;
    Projections proj;
    void* act = nullptr;
    wg::Workspace gemm;
    size_t layout(uint8_t* base, int64_t ctx, int loops);
};

size_t workspace_bytes(int64_t ctx, int loops);

class Session final : public model::ModelSession {
public:
    explicit Session(const Model& m) : m_(m), shape_(m.loops) {}
    ~Session() override;
    model::Result init();
    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    std::string info_words() const override;
    size_t running_bytes() const override { return shape_.recurrent_bytes(); }
    model::Result running_state(int64_t pos, bool save, core::RunningState& s) override;
    model::Result running_restored(int64_t pos, const uint8_t*) override;
    size_t cells_bytes(int64_t positions) const override { return shape_.bytes_per_token() * positions; }
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    int64_t prompt_checkpoint_rows() const override { return kRows * 32; }

private:
    const Model& m_;
    Footprint shape_;
    Workspace s_;
    cudaStream_t stream_ = nullptr;
    std::vector<void*> buffers_;
    std::vector<Visit> visits_;
    std::array<Modulation, kMaxLoops> seam_{};
    float* recurrent_ = nullptr;
    int64_t pos_ = 0;
    std::map<int64_t, core::CapturedGraph> graphs_;
    core::HeadDraws draws_;
    kernels::SamplerParams sampling_;
    int history_len_ = 0;
    bool have_logits_ = false;
    core::HeadRows head() const { return {s_.logits, stream_, s_.history, history_len_}; }
    model::Result prepare_conditions();
    model::Result run(const int32_t* tokens, int rows, int64_t pos, bool head);
    model::Result sync();
    void product(const Matrix& m, const float* x, float* y, int rows, wg::Epilogue epi = wg::Epilogue::Store);
    void project(const Layer& w, const float* x, int rows);
    void layer(int physical, const Visit& visit, int rows, int64_t cells);
    void forward(int rows, int64_t cells, bool head);
};

}  // namespace basalt::models::dory2

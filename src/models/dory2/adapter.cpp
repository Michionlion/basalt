#include "adapter.hpp"
#include "model.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "pretok_cased.hpp"

namespace basalt::models::dory2 {
namespace {

void split(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {false, false, true});
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override {
        const auto* arch = g.get("general.architecture");
        if (!arch || arch->s != kArch) return "expected a Dory2 model";
        for (const auto& [key, value] : {std::pair{"block_count", kLayers}, {"embedding_length", kWidth},
                                        {"feed_forward_length", kFeed}, {"attention.head_count", kHeads},
                                        {"attention.head_count_kv", kKvHeads}, {"attention.key_length", kHeadDim},
                                        {"context_length", kContext}}) {
            const auto* field = g.get(std::string(kArch) + "." + key);
            if (!field || field->u != (uint64_t) value) return std::string("unexpected dory2.") + key;
        }
        const auto* tokens = g.get("tokenizer.ggml.tokens");
        if (!tokens || tokens->count != kVocab) return "expected the Dory2 vocabulary";
        return {};
    }
    model::ModelDesc describe(const GgufFile&) const override { return description(); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Model>(); }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { dory2::plan_memory(ask, out); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "qwen"}; }
    PreTokenizer pretokenizer() const override { return {kArch, split, true}; }
    model::TokenNames token_names() const override {
        return {{"<|im_end|>", "</s>"}, "<|im_start|>", "", "", "assistant", "system"};
    }
    program::grammar::ToolForm tool_form() const override {
        auto form = program::qwen_tool_form();
        // Dory's template ends even the final call with a newline. If it is
        // only a separator the grammar forces another call instead of EOS.
        form.call_close += '\n';
        return form;
    }
    program::GpuModes gpu_modes() const override { return {0, 0, 0}; }
    int max_slots() const override { return 1; }
    model::KvFormats kv_formats() const override { return {{"fp16"}}; }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        return model::check_kv(kv_formats(), o.kv, "basalt dory2");
    }
    int planned_spec(const program::CommonOptions&) const override { return 0; }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::dory2

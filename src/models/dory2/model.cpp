#include "model.hpp"
#include "session.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/memory_plan.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace basalt::models::dory2 {
namespace {

constexpr int kDefaultContext = 8192;

// The converter lays out the entire gguf section in device order. Validate every slice before
// giving the loader one contiguous read, including padded projection rows and tensor scales.
class Reader {
public:
    Reader(const core::Json& tensors, const uint8_t* data, uint64_t size) : table_(tensors), data_(data), size_(size) {}

    std::string read(Weights& w) {
        auto emb = matrix("model.embed_tokens", kVocab, kWidth);
        if (emb.fmt != Storage::Bf16) return "expected a BF16 embedding";
        w.embedding = reinterpret_cast<const uint16_t*>(emb.w);
        w.norm = vector("model.norm_f.weight", kWidth);
        w.head = matrix("lm_head", kVocab, kWidth);
        w.cond_up = matrix("model.loop_conditioner.mlp.0", kCond, kCond * 2, true);
        w.cond_down = matrix("model.loop_conditioner.mlp.2", kCond, kCond, true);
        w.entry_norm = vector("model.loop_seam.entry_norm.weight", kWidth);
        w.gamma = matrix("model.loop_seam.entry_gamma", kWidth, kCond, true);
        w.beta = matrix("model.loop_seam.entry_beta", kWidth, kCond, true);
        w.gate = matrix("model.loop_seam.exit_gate", kWidth, kCond, true);
        w.mix = matrix("model.loop_seam.input_mix", kWidth, kCond, true);
        w.transition = matrix("model.state_update.proj", kWidth, kWidth, true);
        w.alpha = vector("model.state_update.base_alpha_raw", kWidth);
        for (int p = 0; p < kLayers; ++p) {
            Layer& l = w.layers[p];
            const auto root = "model.layers." + std::to_string(p) + ".";
            l.norm = vector(root + "norm.weight", kWidth);
            if (p >= kInput) {
                const auto c = root + "loop_conditioning.";
                l.gamma = matrix(c + "gamma_head", kWidth, kCond, true);
                l.beta = matrix(c + "beta_head", kWidth, kCond, true);
                l.gate = matrix(c + "gate_head", kWidth, kCond, true);
                l.adapter_gate = matrix(c + "adapter_gate", kCond, kCond, true);
                l.down = matrix(c + "down_proj", kCond, kWidth);
                l.up = matrix(c + "up_proj", kWidth, kCond);
            }
            const auto m = root + "mixer.";
            if (kPattern[p] == 'M') {
                l.expand = matrix(m + "up_proj", kFeed, kWidth);
                l.out = matrix(m + "down_proj", kWidth, kFeed);
            } else if (kPattern[p] == 'A') {
                l.q = matrix(m + "q_proj", kWidth, kWidth);
                l.k = matrix(m + "k_proj", kKv, kWidth);
                l.v = matrix(m + "v_proj", kKv, kWidth);
                l.out = matrix(m + "o_proj", kWidth, kWidth);
            } else {
                l.q = matrix(m + "q_proj", kQ, kWidth);
                l.k = matrix(m + "k_proj", kK, kWidth);
                l.v = matrix(m + "v_proj", kV, kWidth);
                l.z = matrix(m + "z_proj", kWidth, kWidth);
                l.a = matrix(m + "a_proj", kValueHeads, kWidth);
                l.b = matrix(m + "b_proj", kSteps * kValueHeads, kWidth);
                l.out = matrix(m + "out_proj", kWidth, kWidth);
                l.delta.conv = vector(m + "conv1d.weight", kChannels * kTaps);
                l.delta.log_a = vector(m + "A_log", kValueHeads);
                l.delta.dt = vector(m + "dt_bias", kValueHeads);
                l.delta.norm = vector(m + "norm.weight", kWidth);
            }
        }
        if (error_.empty() && used_ != table_.members.size()) return "unexpected tensors in Dory2 pack";
        return error_;
    }

private:
    const core::Json& table_;
    const uint8_t* data_;
    uint64_t size_;
    std::string error_;
    size_t used_ = 0;

    const uint8_t* slice(const std::string& key, int type, int k, int rows, uint64_t size) {
        if (!error_.empty()) return nullptr;
        const auto* t = table_.get(key);
        const auto *fmt = t ? t->get("type_id") : nullptr, *shape = t ? t->get("shape") : nullptr;
        const auto *off = t ? t->get("offset") : nullptr, *bytes = t ? t->get("bytes") : nullptr;
        if (!fmt || fmt->i64() != type || !shape || shape->items.size() != (rows ? 2u : 1u) ||
            shape->items[0].i64() != k || (rows && shape->items[1].i64() != rows) ||
            !bytes || bytes->u64() != size || !off || off->type != core::Json::Type::Int || off->neg ||
            off->u64() % 16 || off->u64() > size_ || size > size_ - off->u64()) {
            error_ = "missing or invalid tensor " + key;
            return nullptr;
        }
        ++used_;
        return data_ + off->u64();
    }

    const float* vector(const std::string& key, int n) {
        return reinterpret_cast<const float*>(slice(key, 0, n, 0, size_t(n) * 4));
    }

    Matrix matrix(const std::string& base, int rows, int k, bool bias = false) {
        if (!error_.empty()) return {};
        const auto key = base + ".weight";
        const auto* t = table_.get(key);
        const auto* type = t ? t->get("type_id") : nullptr;
        Matrix m;
        m.k = k;
        m.rows = rows;
        m.fmt = type ? Storage(type->i64()) : Storage::Bf16;
        size_t bytes = size_t(k) * rows;
        switch (m.fmt) {
            case Storage::Bf16: bytes *= 2; break;
            case Storage::Mxfp8: bytes = bytes / 32 * 33; break;
            case Storage::Nvfp4:
                m.rows = (rows + 127) / 128 * 128;
                bytes = size_t(k) * m.rows / 16 * 9;
                m.scale = vector(base + ".scale", 1);
                break;
            default: error_ = "unsupported matrix type for " + base; return {};
        }
        m.w = slice(key, int(m.fmt), k, m.rows, bytes);
        if (bias) m.bias = vector(base + ".bias", rows);
        return m;
    }
};

}  // namespace

Footprint::Footprint(int loops) {
    visits(loops, [&](int p, int loop) {
        attention += kPattern[p] == 'A';
        recurrent += kPattern[p] == 'G';
        conditioned += loop >= 0;
    });
}

Model::~Model() {
    if (memory_) cudaFree(memory_);
}

model::Result Model::plan(const model::LoadRequest& req, core::LoadPlan& reads, Sessions&) {
    if (req.paths.size() != 1 || req.sessions != 1 || req.vision || req.spec > 1 || req.gpus.cards.size() > 1)
        return failure("expected one pack, one card and one text session without speculation");
    if (!req.kv.empty() && req.kv != "fp16") return failure("Dory2 uses FP16 KV");
    ctx_ = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (ctx_ < 1024 || ctx_ > kContext) return failure("context must be between 1024 and 262144");
    core::ModelFile file;
    std::string err;
    if (!file.open(req.paths.front(), err) || !file.load_meta(err)) return failure(err);
    const auto* section = file.find("gguf");
    const auto *arch = file.meta().get("arch"), *tensors = file.meta().get("tensors"), *kv = file.meta().get("gguf_kv");
    const auto* pattern = kv ? kv->get("dory2.layer_types") : nullptr;
    if (!section || !arch || arch->s != kArch || !tensors || !pattern || pattern->s != kPattern)
        return failure("expected a Dory2.0 4B pack");
    weight_bytes = section->bytes;
    if (cudaGetDevice(&device) != cudaSuccess) return failure("cannot select the GPU");
    size_t free = 0, total = 0;
    if (cudaMemGetInfo(&free, &total) != cudaSuccess) return failure("cannot read free GPU memory");
    const Footprint shape(loops);
    const size_t need = weight_bytes + shape.bytes_per_token() * ctx_ + shape.recurrent_bytes() +
                        workspace_bytes(ctx_, loops) + (size_t(req.vram_reserve_mib) << 20);
    if (need > free)
        return {model::Status::Refused, "dory2: need " + std::to_string(need >> 20) + " MiB, " +
                                        std::to_string(free >> 20) + " MiB free. Lower --max-context."};
    if (cudaMalloc(&memory_, weight_bytes) != cudaSuccess) return failure("out of GPU memory for weights");
    err = Reader(*tensors, static_cast<const uint8_t*>(memory_), weight_bytes).read(weights);
    if (!err.empty()) return failure(err);
    core::LoadItem item;
    item.file = reads.file(section->path);
    item.off = section->offset;
    item.bytes = section->bytes;
    item.dev = memory_;
    item.device = device;
    reads.add(item);
    return {};
}

model::Result Model::attach(const model::LoadRequest&, Sessions& sessions) {
    auto session = std::make_unique<Session>(*this);
    if (auto r = session->init(); !r.ok()) return r;
    sessions.push_back(std::move(session));
    return {};
}

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) {
    const auto* section = ask.file ? ask.file->find("gguf") : nullptr;
    if (!section || ask.cards.size() != 1) {
        out.reason = "Dory2 needs a pack and a single card";
        return;
    }
    out.kv = "fp16";
    out.context = ask.context > 0 ? ask.context : kDefaultContext;
    out.longest = kContext;
    out.host.available = ask.host_available;
    const Footprint shape(kDefaultLoops);
    model::CardMemory c;
    c.device = ask.cards.front().device;
    c.role = "main";
    c.free = ask.cards.front().free;
    c.total = ask.cards.front().total;
    c.reserve = uint64_t(ask.req.vram_reserve_mib) << 20;
    c.weights = core::cuda_malloc_bytes(section->bytes);
    c.kv_per_token = shape.bytes_per_token();
    c.kv = c.kv_full = c.kv_per_token * out.context + shape.recurrent_bytes();
    c.workspace = workspace_bytes(out.context, kDefaultLoops);
    if (out.context < 1024 || out.context > kContext) out.why = "Dory2 context must be between 1024 and 262144";
    else if (c.used() + c.reserve > c.free) out.why = "Dory2 exceeds available GPU memory. Lower --max-context.";
    out.cards.push_back(c);
}

}  // namespace basalt::models::dory2

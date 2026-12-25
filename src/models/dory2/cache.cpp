// Recurrent state is a snapshot at exactly one prefix. Attention cells can be saved by range.
#include "session.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"

namespace basalt::models::dory2 {
namespace {

constexpr int kFp16 = 3;

}  // namespace

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& s) {
    if (pos < 0 || pos > m_.context() || (save && pos != pos_))
        return failure("checkpoint does not match the recurrent state");
    s.stream = stream_;
    s.regions.push_back({recurrent_, running_bytes()});
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    if (pos < 0 || pos > m_.context()) return failure("checkpoint position outside context");
    have_logits_ = false;
    pos_ = pos;
    return {};
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > pos_) return failure("invalid prefix to save");
    if (auto r = sync(); !r.ok()) return r;
    const size_t bytes = size_t(positions) * kKv * 2;
    const auto save = [bytes](const uint16_t* src, core::ConversationBuffer& dst) {
        dst.resize_for_overwrite(bytes);
        return dst.visit(0, bytes, [src](uint8_t* p, size_t n, size_t off) {
            return core::device_copy(p, reinterpret_cast<const uint8_t*>(src) + off, n, cudaMemcpyDeviceToHost) == cudaSuccess;
        });
    };
    kv.clear();
    for (const auto& v : visits_) {
        if (!v.kc) continue;
        auto& k = kv.emplace_back();
        k.format = kFp16;
        k.page_size = 1;
        k.cells = positions;
        k.heads = kKvHeads;
        k.head_dim = kHeadDim;
        if (!save(v.kc, k.k) || !save(v.vc, k.v)) return failure("saving the attention cache failed");
    }
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context() || kv.size() != size_t(shape_.attention))
        return failure("attention cache shape mismatch");
    const size_t bytes = size_t(positions) * kKv * 2;
    for (const auto& k : kv)
        if (k.format != kFp16 || k.page_size != 1 || k.cells != positions || k.heads != kKvHeads ||
            k.head_dim != kHeadDim || k.k.size() < bytes || k.v.size() < bytes)
            return failure("incompatible attention cache");
    if (auto r = sync(); !r.ok()) return r;
    const auto restore = [bytes](uint16_t* dst, const core::ConversationBuffer& src) {
        return src.visit(0, bytes, [dst](const uint8_t* p, size_t n, size_t off) {
            return core::device_copy(reinterpret_cast<uint8_t*>(dst) + off, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
        });
    };
    size_t i = 0;
    for (const auto& v : visits_) {
        if (!v.kc) continue;
        if (!restore(v.kc, kv[i].k) || !restore(v.vc, kv[i].v)) {
            pos_ = -1;
            return failure("restoring the attention cache failed");
        }
        ++i;
    }
    return {};
}

}  // namespace basalt::models::dory2

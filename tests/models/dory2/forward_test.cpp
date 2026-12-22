// With a local pack, check a fresh conversation, checkpoint replay and independent recurrent visits.
#include "models/dory2/adapter.hpp"
#include "models/dory2/geometry.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace basalt;
using namespace basalt::models::dory2;

namespace {

void check(bool ok, const std::string& why) {
    if (!ok) {
        std::printf("FAIL %s\n", why.c_str());
        std::exit(1);
    }
}

void check(model::Result r) { check(r.ok(), r.message); }

// A fused scaled residual rounds once at wider prompt widths. Check the distribution
// after rechunking, but require exact replay of a checkpoint with the same suffix.
void check_split(const std::vector<float>& a, const std::vector<float>& b) {
    const auto log_z = [](const auto& row) {
        const double hi = *std::max_element(row.begin(), row.end());
        double sum = 0;
        for (float v : row) sum += std::exp(v - hi);
        return hi + std::log(sum);
    };
    const double za = log_z(a), zb = log_z(b);
    double kl = 0;
    for (size_t i = 0; i < a.size(); ++i) kl += std::exp(a[i] - za) * ((a[i] - za) - (b[i] - zb));
    const auto best = std::max_element(a.begin(), a.end()) - a.begin();
    const double gap = *std::max_element(b.begin(), b.end()) - b[best];
    std::printf("rechunked prompt KL %.6g, top-token gap %.6g\n", kl, gap);
    check(kl < 0.01 && gap < 0.25, "prompt chunking changed the next-token distribution");
}

}  // namespace

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : std::getenv("BASALT_DORY2_PACK");
    int count = 0;
    if (!path || !*path || cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
    auto adapter = make_adapter();
    model::LoadRequest req;
    req.paths = {path};
    req.max_context = 2048;
    model::Started loaded;
    check(adapter->start(req, loaded));
    auto& s = *loaded.sessions.at(0);
    check(s.prepare());
    check(s.cells_bytes(1) == 9 * 2 * kKv * sizeof(uint16_t), "one KV pair per attention visit");
    check(s.running_bytes() == 34 * (kState + kHistory) * sizeof(float), "one recurrent state per delta visit");

    std::vector<int32_t> tokens(1153);
    for (size_t j = 0; j < tokens.size(); ++j) tokens[j] = 1024 + int((j * 59) % 3000);
    const auto prefill = [&](int pos, int n) {
        model::PrefillRequest r;
        r.tokens = tokens.data() + pos;
        r.pos = pos;
        r.n_tokens = n;
        check(s.prefill_chunk(r));
    };
    const auto predict = [&](int pos) {
        model::DecodeRequest r;
        std::vector<float> row(kVocab);
        r.logits = row.data();
        r.pos = pos;
        r.tokens = tokens.data() + pos;
        r.n_tokens = 1;
        int32_t pick = -1;
        r.next_token = &pick;
        check(s.decode_window(r));
        check(std::all_of(row.begin(), row.end(), [](float v) { return std::isfinite(v); }), "finite logits");
        check(pick == std::max_element(row.begin(), row.end()) - row.begin(), "greedy token");
        return row;
    };

    prefill(0, 130);
    core::RunningState save;
    check(s.running_state(130, true, save));
    std::vector<uint8_t> bytes(save.bytes());
    std::string err;
    check(core::running_copy_out(save, bytes.data(), err), err);
    std::vector<core::ConversationKv> cells;
    check(s.save_cells(cells, 130));
    auto expected = predict(130);
    core::RunningState stale;
    check(!s.running_state(130, true, stale).ok(), "cannot save past recurrent state");

    tokens[0] += 2000;
    prefill(0, 57);
    auto other = predict(57);
    check(other != expected, "the second conversation has its own logits");
    tokens[0] -= 2000;
    check(!s.restore_cells(cells, 129).ok(), "incompatible prefix rejected");
    check(s.restore_cells(cells, 130));
    core::RunningState restore;
    check(s.running_state(130, false, restore));
    check(core::running_copy_in(restore, bytes.data(), err), err);
    check(s.running_restored(130, bytes.data()));
    check(predict(130) == expected, "checkpoint restores all visits exactly");

    prefill(0, 130);
    check(predict(130) == expected, "reset clears the state and convolution history");
    prefill(0, 64);
    prefill(64, 66);
    check(predict(130) == expected, "splitting at a chunk boundary preserves logits");
    prefill(0, 7);
    prefill(7, 46);
    prefill(53, 77);
    check_split(expected, predict(130));
    prefill(0, 128);
    predict(128);
    predict(129);
    check_split(expected, predict(130));
    prefill(0, 1);
    model::DecodeRequest invalid;
    invalid.tokens = tokens.data();
    invalid.n_tokens = 1;
    invalid.pos = 4;
    check(!s.decode_window(invalid).ok(), "cannot skip recurrent steps");
    int32_t bad = kVocab;
    invalid.tokens = &bad;
    invalid.pos = 1;
    check(!s.decode_window(invalid).ok(), "cannot read outside the embedding");
    prefill(0, 1152);
    const auto wide = predict(1152);
    prefill(0, 1009);
    prefill(1009, 143);
    check_split(wide, predict(1152));
    std::printf("OK Dory2 reset, checkpoint and continuation\n");
    return 0;
}

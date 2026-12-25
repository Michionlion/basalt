// Dory2.0 4B. Physical layers hold weights. Each visit owns a separate recurrent state or KV cache.
#pragma once

namespace basalt::models::dory2 {

inline constexpr const char* kArch = "dory2";
inline constexpr char kPattern[] = "GMGMGAMGMGMGAMGMGMGAMGMGMGAMGMGMGAMGMGMGMGAMGMGMGMGM";
inline constexpr int kLayers = sizeof(kPattern) - 1, kInput = 14, kRecurrent = 24, kTail = kInput + kRecurrent;
inline constexpr int kMaxLoops = 4, kDefaultLoops = 2;
inline constexpr int kContext = 262144, kWidth = 3072, kVocab = 131072, kFeed = 12288, kCond = 256;
inline constexpr int kKv = 1024, kHeads = 24, kKvHeads = 8, kHeadDim = 128;
inline constexpr int kValueHeads = 96, kValue = 32, kGroups = 8, kKey = 64, kSteps = 3;
inline constexpr int kQ = kGroups * kKey, kK = kQ * kSteps, kV = kWidth * kSteps, kChannels = kV + kK + kQ;
inline constexpr int kTaps = 4, kHistory = (kTaps - 1) * kChannels, kState = kWidth * kKey;
inline constexpr float kEps = 1.e-5f;
static_assert(kLayers == 52 && kValueHeads * kValue == kWidth);

template <class Visit>
void visits(int loops, Visit visit) {
    for (int p = 0; p < kInput; ++p) visit(p, -1);
    for (int i = 0; i < loops; ++i)
        for (int p = kInput; p < kTail; ++p) visit(p, i);
    for (int p = kTail; p < kLayers; ++p) visit(p, loops - 1);
}

}  // namespace basalt::models::dory2

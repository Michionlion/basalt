#include "basalt/program/expert_spill.hpp"

#include <cstdio>
#include <string>

int run_expert_spill_test() {
    using basalt::program::ExpertSpill;
    using basalt::program::spill_refusal;
    int failures = 0;
    const auto check = [&](bool ok, const char* text) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", text);
        if (!ok) ++failures;
    };
    const auto has = [](const std::string& s, const char* part) { return s.find(part) != std::string::npos; };
    constexpr uint64_t kGiB = 1ull << 30;
    const std::string one = spill_refusal(ExpertSpill{1, 24576, 1}, "RAM");
    check(has(one, "1 experts (0.0 GiB)") && has(one, "about 0.5 GiB more RAM"), "one expert still asks for half a GiB");
    check(has(spill_refusal(ExpertSpill{9, 24576, kGiB / 4}, "RAM"), "about 0.5 GiB more"), "a quarter GiB fits the first half");
    check(has(spill_refusal(ExpertSpill{9, 24576, kGiB}, "RAM"), "about 1.5 GiB more"), "the margin rounds up");
    const std::string big = spill_refusal(ExpertSpill{24576, 24576, 400 * kGiB},
                                          "commit charge (RAM plus page file; GPU memory counts too)");
    check(has(big, "about 400.5 GiB more commit charge") && has(big, "(--require-resident-experts)"),
          "a large model's message is whole");
    return failures;
}

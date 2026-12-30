#include "arch/quota.h"
#include "test.h"

#include <vector>

using namespace culkan;

namespace {

constexpr Topology kRtx4090{64, 11};
constexpr Topology kA800{54, 7};
constexpr Topology kOrin{8, 2};

std::vector<unsigned> balanced_quotas(Topology gpu) {
    std::vector<unsigned> found;
    for (unsigned q = 1; q <= gpu.tpcs; q++)
        if (balanced_quota(gpu, q) == q) found.push_back(q);
    return found;
}

} // namespace

TEST(every_gpc_keeps_one_tpc_for_graphics) {
    CHECK_EQ(max_quota(kRtx4090), 53u);
    CHECK_EQ(max_quota(kA800), 47u);
    CHECK_EQ(max_quota(kOrin), 6u);
}

TEST(a_quota_is_limited_to_what_the_gpu_can_use) {
    CHECK_EQ(limit_quota(kRtx4090, 0), 1u);
    CHECK_EQ(limit_quota(kRtx4090, 8), 8u);
    CHECK_EQ(limit_quota(kRtx4090, 64), 53u);
}

TEST(balanced_quotas_of_the_tested_gpus) {
    CHECK(balanced_quotas(kRtx4090) == (std::vector<unsigned>{9, 20, 31, 42, 53}));
    CHECK(balanced_quotas(kA800) == (std::vector<unsigned>{5, 12, 19, 26, 33, 40, 47}));
    CHECK(balanced_quotas(kOrin) == (std::vector<unsigned>{2, 4, 6}));
}

TEST(rounding_goes_down_to_a_balanced_quota) {
    CHECK_EQ(balanced_quota(kRtx4090, 60), 53u);
    CHECK_EQ(balanced_quota(kRtx4090, 41), 31u);
    CHECK_EQ(balanced_quota(kRtx4090, 9), 9u);
    CHECK_EQ(balanced_quota(kRtx4090, 3), 9u); // the smallest one there is
}

TEST(an_unknown_gpu_gets_the_lowest_quota) {
    CHECK_EQ(limit_quota({}, 20), 1u);
    CHECK_EQ(balanced_quota({}, 0), 1u);
    CHECK_EQ(balanced_quota({}, 20), 1u);
}

TEST(quotas_are_valid_on_any_gpu) {
    for (unsigned gpcs = 1; gpcs <= 12; gpcs++)
        for (unsigned tpcs = gpcs + 1; tpcs <= 90; tpcs++)
            for (unsigned asked = 0; asked <= 100; asked++) {
                const Topology gpu{tpcs, gpcs};
                const unsigned balanced = balanced_quota(gpu, asked);
                CHECK(balanced >= 1 && balanced <= max_quota(gpu));
                CHECK_EQ((tpcs - balanced) % gpcs, 0u);
                CHECK(limit_quota(gpu, asked) >= 1 && limit_quota(gpu, asked) <= max_quota(gpu));
            }
}

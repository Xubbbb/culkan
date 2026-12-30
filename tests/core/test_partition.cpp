#include "core/partition.h"
#include "test.h"

using namespace culkan;

namespace {

constexpr Topology kRtx4090{64, 11};
constexpr Topology kOrin{8, 2};

Partition switched_off() { return {std::nullopt, CULKAN_CAP_BESIDE_GRAPHICS}; }
Partition with_quota(unsigned tpcs) { return {tpcs, CULKAN_CAP_BESIDE_GRAPHICS}; }

} // namespace

TEST(partitioning_is_off_until_someone_asks_for_it) {
    CHECK(!switched_off().requested());
    CHECK(!switched_off().setting_for(kRtx4090));
}

TEST(a_quota_at_the_start_switches_partitioning_on) {
    const auto setting = with_quota(20).setting_for(kRtx4090);
    CHECK(setting.has_value());
    CHECK_EQ(setting->mode, CULKAN_INTER_SM);
    CHECK_EQ(setting->quota.value_or(0), 20u);
}

TEST(a_mode_switches_partitioning_on_later) {
    Partition partition = switched_off();
    partition.set_mode(CULKAN_INTER_SM);
    CHECK_EQ(partition.requested()->mode, CULKAN_INTER_SM);
    CHECK(!partition.requested()->quota); // NVIDIA's own quota applies until someone asks for one
}

TEST(a_quota_switches_partitioning_on_later_in_the_mode_where_it_works) {
    Partition partition = switched_off();
    partition.set_quota(20);
    CHECK_EQ(partition.requested()->mode, CULKAN_INTER_SM);
    CHECK_EQ(partition.requested()->quota.value_or(0), 20u);
}

TEST(a_quota_does_not_override_a_mode_the_program_has_selected) {
    Partition partition = switched_off();
    partition.set_mode(CULKAN_INTRA_SM);
    partition.set_quota(31);
    CHECK_EQ(partition.requested()->mode, CULKAN_INTRA_SM);
    partition.set_mode(CULKAN_INTER_SM);
    CHECK_EQ(partition.requested()->quota.value_or(0), 31u);
}

TEST(a_cap_alone_does_not_switch_partitioning_on) {
    Partition partition = switched_off();
    partition.set_cap(CULKAN_CAP_ALWAYS);
    CHECK(!partition.requested());
    partition.set_quota(20);
    CHECK_EQ(partition.requested()->cap, CULKAN_CAP_ALWAYS);
}

TEST(a_quota_is_used_exactly_as_given) {
    CHECK_EQ(*with_quota(8).setting_for(kRtx4090)->quota, 8u); // not balanced, but a valid choice
}

TEST(each_gpu_follows_the_same_request_as_far_as_it_can) {
    const Partition partition = with_quota(60);
    CHECK_EQ(*partition.setting_for(kRtx4090)->quota, 53u);
    CHECK_EQ(*partition.setting_for(kOrin)->quota, 6u);
}

TEST(a_stored_quota_always_fits_the_hardware) {
    Partition partition = switched_off();
    CHECK_EQ(partition.set_quota(0), 1u);
    CHECK_EQ(partition.set_quota(4000000000u), 511u);
}

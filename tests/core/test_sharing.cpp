#include "core/sharing.h"
#include "test.h"

using namespace culkan;

namespace {

constexpr CudaContext kFirst  = 1;
constexpr CudaContext kSecond = 2;

// Vulkan creates its device.
void start_vulkan(Sharing &sharing) {
    if (sharing.wanted()) sharing.graphics_ready();
}

// CUDA creates a context with eight channels. Returns whether they joined.
bool start_cuda(Sharing &sharing, CudaContext context) {
    if (!sharing.cuda_starting(context)) return false;
    for (int i = 0; i < 8; i++) sharing.channel_joined(context);
    return true;
}

void check_status(const Sharing &sharing, culkan_state_t state, culkan_reason_t reason,
                  unsigned channels) {
    const Sharing::Status status = sharing.status();
    CHECK_EQ(status.state, state);
    CHECK_EQ(status.reason, reason);
    CHECK_EQ(status.channels, channels);
}

} // namespace

TEST(cuda_joins_when_vulkan_starts_first) {
    Sharing sharing(true);
    check_status(sharing, CULKAN_WAITING, CULKAN_NO_REASON, 0);
    start_vulkan(sharing);
    check_status(sharing, CULKAN_WAITING, CULKAN_NO_REASON, 0);
    CHECK(start_cuda(sharing, kFirst));
    check_status(sharing, CULKAN_ACTIVE, CULKAN_NO_REASON, 8);
}

TEST(sharing_is_not_active_until_a_channel_has_joined) {
    Sharing sharing(true);
    start_vulkan(sharing);
    CHECK(sharing.cuda_starting(kFirst));
    check_status(sharing, CULKAN_WAITING, CULKAN_NO_REASON, 0);
}

TEST(all_cuda_contexts_join) {
    Sharing sharing(true);
    start_vulkan(sharing);
    CHECK(start_cuda(sharing, kFirst));
    CHECK(start_cuda(sharing, kSecond));
    check_status(sharing, CULKAN_ACTIVE, CULKAN_NO_REASON, 16);
}

TEST(nothing_happens_when_sharing_is_switched_off) {
    Sharing sharing(false);
    CHECK(!sharing.wanted());
    start_vulkan(sharing);
    CHECK(!start_cuda(sharing, kFirst));
    check_status(sharing, CULKAN_OFF, CULKAN_NO_REASON, 0);
}

TEST(cuda_cannot_join_if_it_starts_first) {
    Sharing sharing(true);
    CHECK(!start_cuda(sharing, kFirst));
    check_status(sharing, CULKAN_INACTIVE, CULKAN_CUDA_STARTED_FIRST, 0);
}

TEST(vulkan_is_left_alone_while_cuda_runs_on_its_own) {
    Sharing sharing(true);
    start_cuda(sharing, kFirst);
    CHECK(!sharing.wanted());
    CHECK(!start_cuda(sharing, kSecond));
    check_status(sharing, CULKAN_INACTIVE, CULKAN_CUDA_STARTED_FIRST, 0);
}

// Some programs create a CUDA context just to look at the GPU, and destroy it before they start.
TEST(a_cuda_context_that_is_gone_does_not_prevent_sharing) {
    Sharing sharing(true);
    start_cuda(sharing, kFirst);
    sharing.cuda_gone(kFirst);
    check_status(sharing, CULKAN_WAITING, CULKAN_NO_REASON, 0);
    start_vulkan(sharing);
    CHECK(start_cuda(sharing, kSecond));
    check_status(sharing, CULKAN_ACTIVE, CULKAN_NO_REASON, 8);
}

// Some programs create a Vulkan device just to look at the GPU, and then another one to render.
TEST(cuda_joins_the_second_vulkan_device_if_the_first_is_gone) {
    Sharing sharing(true);
    start_vulkan(sharing);
    sharing.graphics_gone();
    check_status(sharing, CULKAN_WAITING, CULKAN_NO_REASON, 0);
    CHECK(sharing.wanted());
    start_vulkan(sharing);
    CHECK(start_cuda(sharing, kFirst));
    check_status(sharing, CULKAN_ACTIVE, CULKAN_NO_REASON, 8);
}

TEST(only_one_graphics_context_is_prepared_at_a_time) {
    Sharing sharing(true);
    start_vulkan(sharing);
    CHECK(!sharing.wanted());
}

TEST(cuda_stays_behind_when_vulkan_closes) {
    Sharing sharing(true);
    start_vulkan(sharing);
    start_cuda(sharing, kFirst);
    sharing.graphics_gone();
    check_status(sharing, CULKAN_INACTIVE, CULKAN_GRAPHICS_CLOSED, 0);

    // It keeps running, and can even open more channels, but it shares with nobody.
    sharing.channel_joined(kFirst);
    check_status(sharing, CULKAN_INACTIVE, CULKAN_GRAPHICS_CLOSED, 0);

    // Once it is gone, CUDA can share again.
    sharing.cuda_gone(kFirst);
    CHECK(sharing.wanted());
    start_vulkan(sharing);
    CHECK(start_cuda(sharing, kSecond));
    check_status(sharing, CULKAN_ACTIVE, CULKAN_NO_REASON, 8);
}

TEST(a_failed_step_leaves_cuda_on_its_own) {
    Sharing sharing(true);
    start_vulkan(sharing);
    CHECK(sharing.cuda_starting(kFirst));
    sharing.join_failed(kFirst, CULKAN_DRIVER_REFUSED);
    check_status(sharing, CULKAN_INACTIVE, CULKAN_DRIVER_REFUSED, 0);
    CHECK(!start_cuda(sharing, kSecond));
    check_status(sharing, CULKAN_INACTIVE, CULKAN_DRIVER_REFUSED, 0);
}

TEST(a_later_failure_is_reported_while_the_first_context_keeps_sharing) {
    Sharing sharing(true);
    start_vulkan(sharing);
    start_cuda(sharing, kFirst);
    CHECK(sharing.cuda_starting(kSecond));
    sharing.join_failed(kSecond, CULKAN_DRIVER_REFUSED);
    check_status(sharing, CULKAN_ACTIVE, CULKAN_DRIVER_REFUSED, 8);
    sharing.cuda_gone(kSecond);
    check_status(sharing, CULKAN_ACTIVE, CULKAN_NO_REASON, 8);
}

TEST(the_backend_can_give_a_better_reason) {
    Sharing sharing(true);
    CHECK(!sharing.cuda_starting(kFirst));
    sharing.join_failed(kFirst, CULKAN_GRAPHICS_UNSUITABLE);
    check_status(sharing, CULKAN_INACTIVE, CULKAN_GRAPHICS_UNSUITABLE, 0);
}

TEST(sharing_can_be_ruled_out_for_a_gpu) {
    Sharing sharing(true);
    sharing.rule_out(CULKAN_UNKNOWN_DRIVER);
    CHECK(!sharing.wanted());
    CHECK(!start_cuda(sharing, kFirst));
    check_status(sharing, CULKAN_INACTIVE, CULKAN_UNKNOWN_DRIVER, 0);
}

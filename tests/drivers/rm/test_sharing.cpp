// How CUDA gets into a graphics context, and when it stays outside.
#include "fake_programs.h"
#include "log_capture.h"
#include "test.h"

#include <algorithm>
#include <functional>
#include <sys/ioctl.h>

using namespace culkan;
using namespace culkan::rm;
using namespace test;

namespace {

long own_calls(const Process &process, const std::string &name) {
    return std::count(process.kernel.own_calls.begin(), process.kernel.own_calls.end(), name);
}

FakeGpu a100() { // Vulkan's driver has no switch buffer there.
    FakeGpu gpu        = second_gpu();
    gpu.architecture   = 0x170;
    gpu.implementation = 0x0;
    gpu.tpcs           = {8, 8, 8, 8, 8, 8, 8, 8};
    return gpu;
}

FakeGpu blackwell() { // This is a chip that Culkan does not support.
    FakeGpu gpu;
    gpu.architecture = 0x1b0;
    return gpu;
}

void check_inactive(const Process &process, culkan_reason_t reason) {
    CHECK_EQ(process.status().sharing, CULKAN_INACTIVE);
    CHECK_EQ(process.status().sharing_reason, reason);
    CHECK_EQ(process.status().channels, 0u);
}

} // namespace

// ---- Joining ----

TEST(cuda_joins_a_graphics_context) {
    Process    process;
    FakeVulkan vulkan(process);
    const auto device = vulkan.create_device();
    CHECK_EQ(process.status().sharing, CULKAN_WAITING);

    FakeCuda cuda(process);
    auto     context = cuda.create_context();
    CHECK(context.works);
    CHECK_EQ(process.kernel.shared_channels(), 8);
    CHECK_EQ(process.status().sharing, CULKAN_ACTIVE);
    CHECK_EQ(process.status().channels, 8u);

    cuda.destroy_context(context);
    CHECK_EQ(process.status().sharing, CULKAN_WAITING);
    CHECK_EQ(process.kernel.leftovers_for_cuda(), "");
    vulkan.destroy_device(device);
    CHECK_EQ(process.status().sharing, CULKAN_WAITING);
    CHECK_EQ(process.kernel.leftovers(), "");
}

TEST(only_the_shared_context_drops_its_depth_culling_data) {
    Process    process;
    FakeVulkan vulkan(process);
    const auto device = vulkan.create_device();
    CHECK_EQ(vulkan.context(device).saves_depth_culling, false);
    CHECK_EQ(process.kernel.context(vulkan.client(), device.other_group).saves_depth_culling, true);
}

TEST(several_cuda_contexts_join_and_share_one_mapping_of_the_switch_buffer) {
    Process    process;
    FakeVulkan vulkan(process);
    vulkan.create_device();
    FakeCuda cuda(process);
    auto     first  = cuda.create_context();
    auto     second = cuda.create_context();
    CHECK(first.works && second.works);
    CHECK_EQ(process.kernel.shared_channels(), 16);
    CHECK_EQ(process.status().channels, 16u);
    CHECK_EQ(own_calls(process, "map for CUDA"), 1);

    cuda.destroy_context(first);
    CHECK_EQ(process.kernel.shared_channels(), 8);
    CHECK_EQ(process.status().channels, 8u);
    cuda.destroy_context(second);
    CHECK_EQ(process.kernel.leftovers_for_cuda(), "");
}

TEST(the_next_cuda_context_gets_the_switch_buffer_again) {
    Process    process;
    FakeVulkan vulkan(process);
    vulkan.create_device();
    FakeCuda cuda(process);
    for (int i = 1; i <= 3; i++) {
        auto context = cuda.create_context();
        CHECK(context.works);
        CHECK_EQ(process.status().sharing, CULKAN_ACTIVE);
        CHECK_EQ(own_calls(process, "map for CUDA"), i);
        cuda.destroy_context(context);
        CHECK_EQ(own_calls(process, "unmap for CUDA"), i);
        CHECK_EQ(process.kernel.leftovers_for_cuda(), "");
    }
}

TEST(the_switch_buffer_is_replaced_if_vulkan_has_a_new_one) {
    Process    process;
    FakeVulkan vulkan(process);
    FakeCuda   cuda(process);
    cuda.keeps_address_spaces = true;
    for (int i = 1; i <= 2; i++) {
        const auto device  = vulkan.create_device();
        auto       context = cuda.create_context();
        CHECK_EQ(process.kernel.shared_channels(), 8);
        CHECK_EQ(own_calls(process, "map for CUDA"), i);
        CHECK_EQ(own_calls(process, "unmap for CUDA"), i - 1);
        cuda.destroy_context(context);
        vulkan.destroy_device(device);
    }
    cuda.close(cuda.uvm_file());
    CHECK_EQ(process.kernel.leftovers(), "");
}

TEST(an_address_space_ends_when_its_file_is_closed) {
    Process    process;
    FakeVulkan vulkan(process);
    vulkan.create_device();
    FakeCuda cuda(process);
    cuda.keeps_address_spaces = true;
    auto context              = cuda.create_context();
    cuda.destroy_context(context);
    cuda.reopen_uvm(); // The mapping of the switch buffer is gone, too.
    CHECK(cuda.create_context().works);
    CHECK_EQ(process.kernel.shared_channels(), 8);
}

// ---- When one side ends ----
//
// In all tests, the GPU complains if the macro engine is still in a subcontext of CUDA when that ends, or if it could
// still save its state in Vulkan's memory when Vulkan leaves the context to CUDA.

TEST(the_macro_engine_leaves_a_subcontext_of_cuda_before_it_ends) {
    Process    process;
    FakeVulkan vulkan(process);
    const auto device = vulkan.create_device();
    FakeCuda   cuda(process);
    auto       first  = cuda.create_context();
    auto       second = cuda.create_context();
    CHECK(vulkan.context(device).commands.empty());

    cuda.destroy_context(first);
    CHECK(vulkan.context(device).commands == (std::vector<std::string>{"object c9c0", "macro engine"}));
    cuda.destroy_context(second);
    CHECK(vulkan.context(device).commands ==
          (std::vector<std::string>{"object c9c0", "macro engine", "macro engine"}));
    CHECK_EQ(own_calls(process, "create c56f"), 1); // The same channel does it each time.
}

TEST(the_macro_engine_leaves_in_time_if_cuda_frees_everything_at_once) {
    const std::function<void(FakeCuda &, FakeCuda::Context &)> ways[] = {
        [](FakeCuda &cuda, FakeCuda::Context &context) { CHECK(cuda.free(context.group)); },
        [](FakeCuda &cuda, FakeCuda::Context &) { CHECK(cuda.free(cuda.client())); },
        [](FakeCuda &cuda, FakeCuda::Context &) { cuda.close(cuda.file()); },
    };
    for (const auto &end : ways) {
        Process    process;
        FakeVulkan vulkan(process);
        const auto device  = vulkan.create_device();
        FakeCuda   cuda(process);
        auto       context = cuda.create_context();
        end(cuda, context);
        CHECK_EQ(vulkan.context(device).commands.size(), 2u);
        CHECK_EQ(process.status().sharing, CULKAN_WAITING);
    }
}

TEST(partitioning_uses_the_same_channel) {
    Process    process;
    FakeVulkan vulkan(process);
    const auto device  = vulkan.create_device();
    FakeCuda   cuda(process);
    auto       context = cuda.create_context();
    cuda.destroy_context(context);
    process.session.set_quota(20);
    process.kernel.run_gpu();
    CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
    CHECK_EQ(vulkan.context(device).quota, 20u);

    context = cuda.create_context();
    cuda.destroy_context(context);
    CHECK_EQ(vulkan.context(device).macro_engine_in.first, vulkan.client());
    CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
    CHECK_EQ(own_calls(process, "create c56f"), 1);
}

TEST(the_macro_engine_can_stay_where_there_is_no_switch_buffer) {
    Process process;
    process.kernel.gpus = {a100()};
    FakeVulkan vulkan(process);
    const auto device = vulkan.create_device({.switch_buffer = false});
    FakeCuda   cuda(process);
    auto       first = cuda.create_context();
    cuda.create_context();
    CHECK_EQ(process.status().sharing, CULKAN_ACTIVE);
    cuda.destroy_context(first);
    vulkan.destroy_device(device);
    CHECK_EQ(own_calls(process, "create c56f"), 0);
}

TEST(the_macro_engine_drops_its_state_when_vulkan_leaves_a_context_to_cuda) {
    Process    process;
    FakeVulkan vulkan(process);
    const auto joined  = vulkan.create_device();
    const auto other   = vulkan.create_device();
    FakeCuda   cuda(process);
    auto       context = cuda.create_context();
    vulkan.destroy_device(other);
    CHECK_EQ(own_calls(process, "create c56f"), 0);
    vulkan.destroy_device(joined);
    CHECK_EQ(own_calls(process, "create c56f"), 1);

    cuda.destroy_context(context); // Now, the engine can stay where it is.
    CHECK_EQ(own_calls(process, "create c56f"), 1);
    CHECK_EQ(process.kernel.leftovers(), "");
}

TEST(channels_that_cuda_creates_later_join_too) {
    Process    process;
    FakeVulkan vulkan(process);
    vulkan.create_device();
    FakeCuda cuda(process);
    auto     context = cuda.create_context();
    CHECK(cuda.create_channel(context, false));
    CHECK_EQ(process.status().channels, 9u);
}

TEST(cuda_can_start_its_group_again_after_it_has_freed_a_channel) {
    Process    process;
    FakeVulkan vulkan(process);
    vulkan.create_device();
    FakeCuda cuda(process);
    auto     context = cuda.create_context();
    CHECK(cuda.free(context.channels.back()));
    ScheduleParameters parameters{1, 0, 0};
    CHECK(cuda.command(context.group, kScheduleGroup, &parameters, sizeof parameters));
}

TEST(a_second_subcontext_follows_the_first) {
    for (const bool joins : {true, false}) {
        Process    process;
        FakeVulkan vulkan(process);
        vulkan.create_device();
        FakeCuda cuda(process);
        if (!joins) process.kernel.refuse = [](unsigned long, uint32_t) { return true; };
        auto context          = cuda.create_group();
        process.kernel.refuse = nullptr;

        SubcontextParameters parameters{0x5c000007, 0, 0};
        context.subcontext = 0x5c0000aa;
        CHECK(cuda.create(context.group, context.subcontext, kSubcontext, &parameters,
                          sizeof parameters));
        cuda.create_channels(context); // The driver refuses them if the subcontext is elsewhere.
        CHECK(context.works);
        CHECK_EQ(process.kernel.shared_channels(), joins ? 8 : 0);
    }
}

TEST(wrapped_calls_are_understood) {
    Process    process(with_quota(20));
    FakeVulkan vulkan(process);
    vulkan.wraps_calls = true;
    const auto device  = vulkan.create_device();
    FakeCuda   cuda(process);
    cuda.wraps_calls = true;
    auto context     = cuda.create_context();
    CHECK(context.works);
    CHECK_EQ(process.kernel.shared_channels(), 8);
    cuda.destroy_context(context);
    vulkan.destroy_device(device);
    CHECK_EQ(process.kernel.leftovers(), "");
}

// ---- Staying outside ----

TEST(cuda_that_starts_first_runs_on_its_own) {
    Process  process;
    FakeCuda cuda(process);
    auto     first = cuda.create_context();
    CHECK(first.works);
    check_inactive(process, CULKAN_CUDA_STARTED_FIRST);

    // As long as it exists, sharing is not worth anything. So Vulkan keeps its depth-culling data.
    LogCapture log(LogLevel::Info);
    FakeVulkan vulkan(process);
    auto       device = vulkan.create_device();
    CHECK(log.contains("CUDA already runs on its own"));
    auto second = cuda.create_context();
    CHECK(second.works);
    CHECK_EQ(process.kernel.shared_channels(), 0);
    CHECK_EQ(vulkan.context(device).saves_depth_culling, true);
    check_inactive(process, CULKAN_CUDA_STARTED_FIRST);
    cuda.destroy_context(first);
    cuda.destroy_context(second);
    CHECK_EQ(process.status().sharing, CULKAN_WAITING);

    // It is too late for this Vulkan device, but CUDA has not started first any more.
    first = cuda.create_context();
    check_inactive(process, CULKAN_GRAPHICS_UNSUITABLE);
    cuda.destroy_context(first);

    vulkan.destroy_device(device);
    device = vulkan.create_device();
    first  = cuda.create_context();
    CHECK_EQ(process.kernel.shared_channels(), 8);
}

TEST(nothing_is_prepared_if_sharing_is_switched_off) {
    Process    process(without_sharing());
    FakeVulkan vulkan(process);
    const auto device = vulkan.create_device();
    FakeCuda   cuda(process);
    CHECK(cuda.create_context().works);
    CHECK_EQ(vulkan.context(device).saves_depth_culling, true);
    CHECK_EQ(process.kernel.shared_channels(), 0);
    CHECK_EQ(process.status().sharing, CULKAN_OFF);
}

TEST(cuda_does_not_join_an_unsuitable_context_and_the_log_says_why) {
    struct Case {
        FakeVulkan::Options options;
        const char         *why;
    };
    for (const Case &unsuitable :
         {Case{{.async_queues = 2, .switch_buffer = false}, "it has no switch buffer"},
          Case{{.async_queues = 2, .channel_without_subcontext = true}, "a channel has no subcontext"},
          Case{{.async_queues = 2, .early_depth_culling = true},
               "it already saves its depth-culling data"}}) {
        Process    process;
        LogCapture log(LogLevel::Info);
        FakeVulkan vulkan(process);
        const auto        device = vulkan.create_device(unsuitable.options);
        const std::string text   = log.text();
        const size_t      line   = text.find("CUDA cannot join the graphics context");
        CHECK(text.find(unsuitable.why, line) != std::string::npos);
        CHECK_EQ(text.rfind("CUDA cannot join"), line); // It says so once.
        CHECK_EQ(vulkan.context(device).saves_depth_culling, true);

        FakeCuda cuda(process);
        CHECK(cuda.create_context().works);
        CHECK_EQ(process.kernel.shared_channels(), 0);
        check_inactive(process, CULKAN_GRAPHICS_UNSUITABLE);
    }
}

TEST(cuda_does_not_join_a_context_after_vulkan_has_freed_its_switch_buffer) {
    Process    process;
    FakeVulkan vulkan(process);
    const auto device = vulkan.create_device();
    for (const Handle memory : device.memory) vulkan.free_memory(memory);
    FakeCuda cuda(process);
    auto     context = cuda.create_context();
    CHECK(context.works);
    CHECK_EQ(process.kernel.shared_channels(), 0);
    check_inactive(process, CULKAN_CUDA_STARTED_FIRST);
    cuda.destroy_context(context);
    CHECK_EQ(process.kernel.leftovers(), "");
}

TEST(a_context_does_not_get_a_switch_buffer_that_has_been_freed) {
    Process    process;
    LogCapture log(LogLevel::Info);
    FakeVulkan vulkan(process);
    vulkan.destroy_device(vulkan.create_device());

    // The second piece gets the handle of the first one, but it is somewhere else.
    vulkan.free_memory(vulkan.allocate_memory({.size = 0x3000, .attributes = kContiguousOnGpu}));
    vulkan.allocate_memory({.size = 0x3000});
    vulkan.create_device({.switch_buffer = false});
    CHECK(log.contains("it has no switch buffer"));
}

TEST(addresses_that_cuda_has_reserved_for_itself_stay_its_own) {
    Process    process;
    FakeVulkan vulkan(process);
    const auto device = vulkan.create_device();
    FakeCuda   cuda(process);
    const auto reserve = [&] {
        ReserveRangeArgs args{vulkan.context(device).switch_buffer_address, 0x3000, 0};
        CHECK_EQ(cuda.call(cuda.uvm_file(), ReserveRangeArgs::kRequest, &args), 0);
        return args.status == 0;
    };
    CHECK(reserve());
    auto context = cuda.create_context();
    CHECK(context.works);
    check_inactive(process, CULKAN_DRIVER_REFUSED);
    cuda.destroy_context(context);
    CHECK_EQ(reserve(), false); // CUDA still has them.
}

// ---- Different GPUs ----

TEST(a_chip_without_a_switch_buffer_does_not_need_one) {
    Process process;
    process.kernel.gpus = {a100()};
    FakeVulkan vulkan(process);
    vulkan.create_device({.switch_buffer = false});
    FakeCuda cuda(process);
    CHECK(cuda.create_context().works);
    CHECK_EQ(process.kernel.shared_channels(), 8);
    CHECK_EQ(own_calls(process, "map for CUDA"), 0);
}

// The GPU does not know the command for the macro engine then, so nobody may send it.
TEST(other_memory_of_the_same_size_is_not_taken_for_a_switch_buffer) {
    Process process;
    process.kernel.gpus = {a100()};
    FakeVulkan vulkan(process);
    vulkan.create_device();
    FakeCuda cuda(process);
    auto     context = cuda.create_context();
    CHECK(context.works);
    CHECK_EQ(process.kernel.shared_channels(), 8);
    CHECK_EQ(own_calls(process, "map for CUDA"), 0);
    cuda.destroy_context(context);
    CHECK_EQ(own_calls(process, "create c56f"), 0);
}

TEST(cuda_only_joins_a_graphics_context_on_the_same_gpu) {
    Process process;
    process.kernel.gpus = {FakeGpu{}, a100()};
    FakeVulkan vulkan(process, 1);
    vulkan.create_device();
    FakeCuda cuda(process);
    CHECK_EQ(process.session.status(1, nullptr), -1); // CUDA has opened both GPUs, but uses neither.

    auto on_the_other = cuda.create_context(0);
    auto on_the_same  = cuda.create_context(1);
    CHECK(on_the_other.works && on_the_same.works);
    CHECK_EQ(process.kernel.shared_channels(), 8);
    CHECK_EQ(process.status(0).sharing, CULKAN_ACTIVE);
    CHECK_EQ(process.status(0).chip, std::string("GA100"));
    CHECK_EQ(process.status(0).address, std::string("0000:02:00.0"));
    CHECK_EQ(process.status(0).tpcs, 64u);
    CHECK_EQ(process.status(1).sharing_reason, CULKAN_CUDA_STARTED_FIRST);
    CHECK_EQ(process.status(1).chip, std::string("AD102"));
    CHECK_EQ(process.status(1).address, std::string("0000:01:00.0"));

    cuda.destroy_context(on_the_same);
    CHECK_EQ(process.kernel.leftovers_for_cuda(), "");
}

TEST(each_gpu_shares_its_own_graphics_context) {
    Process process;
    process.kernel.gpus = {FakeGpu{}, a100()};
    FakeVulkan vulkan(process);
    const auto first = vulkan.create_device();
    vulkan.use_gpu(1);
    vulkan.create_device();
    FakeCuda cuda(process);
    CHECK(cuda.create_context(1).works);
    CHECK_EQ(process.status(0).channels, 0u);
    CHECK_EQ(process.status(1).channels, 8u);
    CHECK(cuda.create_context(0).works);
    CHECK_EQ(process.status(0).channels, 8u);
    CHECK_EQ(process.kernel.shared_channels(), 16);

    vulkan.destroy_device(first);
    CHECK_EQ(process.kernel.shared_channels(), 8);
    CHECK_EQ(process.status(0).sharing_reason, CULKAN_GRAPHICS_CLOSED);
    CHECK_EQ(process.status(1).sharing, CULKAN_ACTIVE);
}

// Vulkan's driver uses the same addresses on every GPU, but CUDA can only reserve them once for all.
TEST(two_gpus_have_their_switch_buffers_at_the_same_address) {
    Process process;
    process.kernel.gpus = {FakeGpu{}, second_gpu()};
    FakeVulkan vulkan(process);
    vulkan.create_device();
    vulkan.use_gpu(1);
    vulkan.create_device();
    FakeCuda cuda(process);
    auto     first  = cuda.create_context(0);
    auto     second = cuda.create_context(1);
    CHECK(first.works && second.works);
    CHECK_EQ(process.kernel.shared_channels(), 16);
    CHECK_EQ(own_calls(process, "reserve for CUDA"), 1);
    CHECK_EQ(own_calls(process, "map for CUDA"), 2);

    // The kernel complains if this takes the switch buffer away from the other GPU.
    cuda.destroy_context(first);
    CHECK_EQ(own_calls(process, "unmap for CUDA"), 0);
    first = cuda.create_context(0);
    CHECK_EQ(process.kernel.shared_channels(), 16);
    CHECK_EQ(own_calls(process, "reserve for CUDA"), 1);

    cuda.destroy_context(second);
    cuda.destroy_context(first);
    CHECK_EQ(own_calls(process, "unmap for CUDA"), 1);
    CHECK_EQ(process.kernel.leftovers_for_cuda(), "");
}

TEST(two_gpus_can_have_their_switch_buffers_at_different_addresses) {
    Process process;
    process.kernel.gpus = {FakeGpu{}, second_gpu()};
    FakeVulkan vulkan(process);
    vulkan.create_device();
    vulkan.use_gpu(1);
    vulkan.allocate_memory(); // What follows gets other addresses than on the first GPU.
    vulkan.create_device();
    FakeCuda cuda(process);
    auto     first  = cuda.create_context(0);
    auto     second = cuda.create_context(1);
    CHECK_EQ(process.kernel.shared_channels(), 16);
    CHECK_EQ(own_calls(process, "reserve for CUDA"), 2);
    cuda.destroy_context(first);
    CHECK_EQ(own_calls(process, "unmap for CUDA"), 1);
    cuda.destroy_context(second);
    CHECK_EQ(process.kernel.leftovers_for_cuda(), "");
}

TEST(a_gpu_that_vulkan_only_opens_does_not_count) {
    Process process(with_quota(40));
    process.kernel.gpus = {blackwell(), a100()};
    LogCapture log(LogLevel::Error);
    FakeVulkan vulkan(process, 1);
    CHECK_EQ(process.session.uses_gpu(), false);
    vulkan.create_device();
    CHECK_EQ(process.status(0).chip, std::string("GA100"));
    CHECK_EQ(process.session.set_quota(40), 40);
    culkan_status_t status;
    CHECK_EQ(process.session.status(1, &status), -1);
    CHECK_EQ(log.text(), "");
}

TEST(a_gpu_counts_once_if_two_threads_use_it_at_the_same_time) {
    Process  process;
    FakeCuda cuda(process);
    process.kernel.before_own_call = [&](unsigned) {
        process.kernel.before_own_call = nullptr;
        CHECK(cuda.create_context().works);
    };
    FakeVulkan vulkan(process);
    CHECK(!process.kernel.before_own_call);
    vulkan.create_device();
    culkan_status_t status;
    CHECK_EQ(process.session.status(0, &status), 0);
    CHECK_EQ(process.session.status(1, &status), -1);
}

TEST(groups_that_are_not_for_kernels_stay_outside) {
    constexpr Handle   kDeviceOfCuda = 0x5c000002, kAddressSpace = 0x5c000007;
    constexpr uint32_t kCopyEngine   = 0xb;

    Process    process;
    FakeVulkan vulkan(process);
    vulkan.create_device();
    process.kernel.own_calls.clear();
    FakeCuda cuda(process);
    for (const auto &[address_space, engine] : {std::pair{kAddressSpace, kGraphicsEngine},
                                                std::pair{Handle{0}, kCopyEngine}}) {
        ChannelGroupParameters for_group{0, 0, address_space, engine, 0};
        SubcontextParameters   for_subcontext{kAddressSpace, 0, 0};
        CHECK(cuda.create(kDeviceOfCuda, 1, kChannelGroup, &for_group, sizeof for_group));
        CHECK(cuda.create(1, 2, kSubcontext, &for_subcontext, sizeof for_subcontext));
        CHECK(cuda.free(1));
    }
    CHECK(process.kernel.own_calls.empty());
    CHECK_EQ(process.status().sharing, CULKAN_WAITING);
}

TEST(an_unknown_chip_is_left_alone) {
    Process process(with_quota(20));
    process.kernel.gpus = {blackwell()};
    FakeVulkan vulkan(process);
    const auto device = vulkan.create_device();
    FakeCuda   cuda(process);
    CHECK(cuda.create_context().works);
    CHECK_EQ(process.kernel.shared_channels(), 0);
    CHECK_EQ(vulkan.context(device).saves_depth_culling, true);
    CHECK(vulkan.context(device).commands.empty());
    CHECK_EQ(process.kernel.leftovers(), "");
    check_inactive(process, CULKAN_UNKNOWN_GPU);
    CHECK_EQ(process.status().partition_reason, CULKAN_UNKNOWN_GPU);
}

// ---- Several graphics contexts ----

TEST(cuda_joins_the_first_of_two_vulkan_devices) {
    Process    process;
    LogCapture log(LogLevel::Info);
    FakeVulkan vulkan(process);
    FakeVulkan other(process); // another VkInstance
    const auto first  = vulkan.create_device();
    const auto second = vulkan.create_device();
    CHECK(log.contains("it can already join another one"));
    const auto third  = other.create_device();
    CHECK_EQ(vulkan.context(first).saves_depth_culling, false);
    CHECK_EQ(vulkan.context(second).saves_depth_culling, true);
    CHECK_EQ(other.context(third).saves_depth_culling, true);

    FakeCuda cuda(process);
    CHECK(cuda.create_context().works);
    CHECK_EQ(process.kernel.shared_channels(), 8);
    vulkan.destroy_device(second);
    other.destroy_device(third);
    CHECK_EQ(process.status().sharing, CULKAN_ACTIVE);
    vulkan.destroy_device(first);
    check_inactive(process, CULKAN_GRAPHICS_CLOSED);
}

TEST(a_vulkan_device_that_was_not_prepared_stays_unsuitable) {
    Process    process;
    FakeVulkan vulkan(process);
    const auto first  = vulkan.create_device();
    const auto second = vulkan.create_device();
    vulkan.destroy_device(first);
    CHECK_EQ(process.status().sharing, CULKAN_WAITING);

    FakeCuda cuda(process);
    CHECK(cuda.create_context().works);
    CHECK_EQ(process.kernel.shared_channels(), 0);
    check_inactive(process, CULKAN_GRAPHICS_UNSUITABLE);
    vulkan.destroy_device(second);
}

TEST(cuda_joins_the_next_vulkan_device_when_the_first_is_gone) {
    Process    process;
    FakeVulkan vulkan(process);
    vulkan.destroy_device(vulkan.create_device());
    vulkan.create_device();
    FakeCuda cuda(process);
    CHECK(cuda.create_context().works);
    CHECK_EQ(process.kernel.shared_channels(), 8);
}

// ---- What is freed ----

TEST(cuda_keeps_working_after_vulkan_has_closed_the_context) {
    Process    process;
    FakeVulkan vulkan(process);
    const auto device = vulkan.create_device();
    FakeCuda   cuda(process);
    auto       context = cuda.create_context();
    vulkan.destroy_device(device);
    check_inactive(process, CULKAN_GRAPHICS_CLOSED);

    CHECK(cuda.create_channel(context, true));
    check_inactive(process, CULKAN_GRAPHICS_CLOSED);
    CHECK(process.kernel.leftovers() != ""); // CUDA's handle keeps Vulkan's context alive.
    cuda.destroy_context(context);
    CHECK_EQ(process.status().sharing, CULKAN_WAITING);
    CHECK_EQ(process.kernel.leftovers(), "");
}

TEST(cuda_does_not_join_a_context_that_vulkan_has_closed) {
    Process    process;
    FakeVulkan vulkan(process);
    vulkan.destroy_device(vulkan.create_device());
    FakeCuda cuda(process);
    CHECK(cuda.create_context().works);
    check_inactive(process, CULKAN_CUDA_STARTED_FIRST);
}

TEST(cuda_can_start_and_end_between_any_two_calls_of_vulkan) {
    for (int moment = 0, calls = 1; moment < calls; moment++) {
        Process    process;
        FakeVulkan vulkan(process);
        FakeCuda   cuda(process);
        calls              = 0;
        vulkan.before_call = [&] {
            if (calls++ != moment) return;
            auto context = cuda.create_context();
            CHECK(context.works);
            cuda.destroy_context(context);
        };
        vulkan.destroy_device(vulkan.create_device());
        CHECK_EQ(process.status().sharing, CULKAN_WAITING);
        CHECK_EQ(process.kernel.leftovers(), "");
    }
}

TEST(vulkan_can_end_at_any_moment_of_cuda) {
    for (int moment = 0, moments = 1; moment < moments; moment++) {
        Process    process;
        FakeVulkan vulkan(process);
        const auto device = vulkan.create_device();
        FakeCuda   cuda(process);

        const auto next = [&] {
            if (moments++ == moment) vulkan.destroy_device(device);
        };
        moments                           = 0;
        cuda.before_call                  = next;
        process.kernel.after_program_call = next;
        auto context                      = cuda.create_context();
        CHECK(context.works);
        cuda.destroy_context(context);
        if (moments <= moment) break; // There were fewer moments than before, so Vulkan is still there.
        CHECK_EQ(process.status().sharing, CULKAN_WAITING);
        CHECK_EQ(process.kernel.leftovers(), "");
    }
}

// New objects can get the same handles as old ones.
TEST(cuda_does_not_join_another_context_that_vulkan_creates_at_just_that_moment) {
    Process    process;
    FakeVulkan vulkan(process);
    auto       device = vulkan.create_device();
    const auto group  = device.group;
    FakeCuda   cuda(process);

    process.kernel.before_own_call = [&](unsigned number) {
        if (number != DuplicateArgs::kNumber) return;
        process.kernel.before_own_call = nullptr;
        vulkan.destroy_device(device);
        device = vulkan.create_device();
        CHECK_EQ(device.group, group);
    };
    auto context = cuda.create_context();
    CHECK(context.works);
    CHECK_EQ(process.kernel.shared_channels(), 0);
    CHECK_EQ(vulkan.context(device).saves_depth_culling, true);
    check_inactive(process, CULKAN_GRAPHICS_CLOSED);
    cuda.destroy_context(context);
    CHECK_EQ(process.kernel.leftovers(), "");
}

TEST(a_context_also_ends_when_something_above_its_channels_is_freed) {
    enum { Group, Device, Client };
    for (const int above : {Group, Device, Client}) {
        Process      process(with_quota(20));
        FakeVulkan   vulkan(process);
        const Handle vulkans[] = {vulkan.create_device().group, 0xbeef0003, vulkan.client()};
        FakeCuda     cuda(process);
        const Handle cudas[] = {cuda.create_context().group, 0x5c000002, cuda.client()};
        CHECK_EQ(process.status().sharing, CULKAN_ACTIVE);
        CHECK_EQ(process.status().partition, CULKAN_ACTIVE);

        CHECK(vulkan.free(vulkans[above]));
        check_inactive(process, CULKAN_GRAPHICS_CLOSED);
        CHECK_EQ(process.status().partition, CULKAN_WAITING);
        CHECK(cuda.free(cudas[above]));
        CHECK_EQ(process.status().sharing, CULKAN_WAITING);
        cuda.close(cuda.uvm_file());
        CHECK_EQ(process.kernel.leftovers(), "");
    }
}

TEST(closing_a_file_ends_everything_that_was_created_through_it) {
    Process    process(with_quota(20));
    FakeVulkan vulkan(process);
    vulkan.create_device();
    FakeCuda cuda(process);
    cuda.create_context();
    CHECK_EQ(process.status().sharing, CULKAN_ACTIVE);

    vulkan.close(vulkan.file());
    check_inactive(process, CULKAN_GRAPHICS_CLOSED);
    CHECK_EQ(process.status().partition, CULKAN_WAITING);
    cuda.close(cuda.uvm_file());
    cuda.close(cuda.file());
    CHECK_EQ(process.status().sharing, CULKAN_WAITING);
    CHECK_EQ(process.kernel.leftovers(), "");

    // The next ones may get the same files, and start from the beginning.
    FakeVulkan next(process);
    next.create_device();
    FakeCuda next_cuda(process);
    CHECK(next_cuda.create_context().works);
    CHECK_EQ(process.status().sharing, CULKAN_ACTIVE);
}

TEST(closing_other_files_changes_nothing) {
    Process    process;
    FakeVulkan vulkan(process);
    vulkan.create_device();
    FakeCuda cuda(process);
    cuda.create_context();
    for (int file = -1; file < 2000; file++)
        if (file != vulkan.file() && file != cuda.file() && file != cuda.uvm_file())
            process.session.driver()->on_close(file);
    CHECK_EQ(process.status().sharing, CULKAN_ACTIVE);
    CHECK_EQ(process.status().channels, 8u);
}

TEST(a_group_for_copies_does_not_count) {
    Process                process;
    FakeCuda               cuda(process);
    ChannelGroupParameters for_group{0, 0, 0x5c000007, 0xb, 0};
    CHECK(cuda.create(0x5c000002, 0x5c000012, kChannelGroup, &for_group, sizeof for_group));
    CHECK_EQ(process.session.uses_gpu(), false);
}

TEST(a_group_without_a_subdevice_does_not_count) {
    // Culkan needs the subdevice to find out which GPU this is.
    Process     process;
    FakeLibrary cuda(process, Caller::Cuda);
    CreateArgs  client{};
    CHECK_EQ(cuda.call_rm(client), 0);

    DeviceParameters for_device{};
    CreateArgs       device{};
    device.client = device.parent = client.object;
    device.object                 = 1;
    device.type                   = kDevice;
    device.parameters             = &for_device;
    CHECK_EQ(cuda.call_rm(device), 0);

    ChannelGroupParameters for_group{0, 0, 0, kGraphicsEngine, 0};
    CreateArgs             group{};
    group.client     = client.object;
    group.parent     = device.object;
    group.object     = 2;
    group.type       = kChannelGroup;
    group.parameters = &for_group;
    CHECK_EQ(cuda.call_rm(group), 0);
    CHECK_EQ(group.status, 0u);
    CHECK_EQ(process.session.uses_gpu(), false);
}

TEST(calls_of_other_libraries_pass_through) {
    Process     process(with_quota(20));
    FakeLibrary other(process, Caller::Other);
    CreateArgs  client{};
    CHECK_EQ(other.call_rm(client), 0);
    CHECK_EQ(client.type, 0x41u);
    CHECK_EQ(process.session.uses_gpu(), false);
    CHECK_EQ(process.kernel.own_calls.size(), 0u);

    // The drivers of other devices can have the same requests, and their arguments may be no pointers.
    const int device = process.kernel.open_for_program(FakeKernel::kOtherDevice);
    void     *number = reinterpret_cast<void *>(uintptr_t{1});
    CHECK_EQ(other.call(device, _IOWR('F', WrappedArgs::kNumber, WrappedArgs), number), 0);
}

// When Culkan sends the mode and the quota, and what the status says about them.
#include "drivers/rm/own_channel.h"
#include "fake_programs.h"
#include "log_capture.h"
#include "test.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <optional>
#include <thread>

using namespace culkan;
using namespace culkan::rm;
using namespace test;

namespace {

long count(const std::vector<std::string> &words, const std::string &word) {
    return std::count(words.begin(), words.end(), word);
}

// A program that is already rendering when somebody switches partitioning on.
struct Renderer {
    explicit Renderer(const FakeVulkan::Options &options = {})
        : device(vulkan.create_device(options)) {}

    FakeContext context() { return vulkan.context(device); }

    Process            process;
    FakeVulkan         vulkan{process};
    FakeVulkan::Device device;
};

} // namespace

// ---- Before Vulkan starts ----

TEST(vulkans_driver_is_asked_to_stay_in_inter_sm_mode) {
    Process sharing;
    CHECK_EQ(sharing.kernel.environment_variable("__GL_B9397F2F"), "0");

    Process partitioning(without_sharing(with_quota(20)));
    CHECK_EQ(partitioning.kernel.environment_variable("__GL_B9397F2F"), "0");

    Process by_the_program(without_sharing());
    CHECK_EQ(by_the_program.kernel.environment_variable("__GL_B9397F2F"), "");
    by_the_program.session.set_cap(CULKAN_CAP_ALWAYS); // This does not switch partitioning on.
    CHECK_EQ(by_the_program.kernel.environment_variable("__GL_B9397F2F"), "");
    by_the_program.session.set_mode(CULKAN_INTER_SM);
    CHECK_EQ(by_the_program.kernel.environment_variable("__GL_B9397F2F"), "0");
}

// In intra-SM mode, graphics could leave nothing for CUDA, and large kernels would crash the context.
TEST(async_compute_does_not_change_the_mode_while_cuda_shares) {
    Process    process;
    FakeVulkan vulkan(process);
    auto       device = vulkan.create_device({.async_queues = 2});
    FakeCuda   cuda(process);
    CHECK(cuda.create_context().works);
    CHECK_EQ(process.kernel.shared_channels(), 8);
    for (size_t queue = 0; queue < 2; queue++) {
        vulkan.start_queue(device, queue);
        CHECK_EQ(vulkan.context(device).mode, CULKAN_INTER_SM);
    }
    CHECK(vulkan.context(device).commands.empty()); // Nobody has switched partitioning on.
}

TEST(the_quota_is_there_when_the_program_can_render) {
    Process    process(with_quota(20));
    FakeVulkan vulkan(process);
    auto       device = vulkan.create_device();
    vulkan.start_queue(device);
    CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
    CHECK_EQ(process.status().quota, 20u);

    // Vulkan's driver has reset the quota at the end. But nobody can render without memory.
    vulkan.allocate_memory();
    CHECK_EQ(vulkan.context(device).quota, 20u);
    CHECK_EQ(vulkan.context(device).cap, CULKAN_CAP_BESIDE_GRAPHICS);
    CHECK_EQ(vulkan.context(device).mode, CULKAN_INTER_SM);
    CHECK_EQ(count(vulkan.context(device).commands, "inter-SM"), 2); // the second one after the queue's start
    CHECK_EQ(vulkan.context(device).commands.front(), "object c9c0");
}

TEST(only_the_context_with_async_compute_gets_a_quota) {
    Process    process(with_quota(20));
    FakeVulkan vulkan(process);
    const auto device = vulkan.create_device({.async_queues = 3});
    CHECK(process.kernel.context(vulkan.client(), device.other_group).commands.empty());
    CHECK_EQ(count(process.kernel.own_calls, "create c56f"), 1);
}

TEST(a_mode_without_a_quota_leaves_nvidias_own_quota) {
    Process process;
    process.session.set_mode(CULKAN_INTER_SM);
    FakeVulkan vulkan(process);
    const auto device = vulkan.create_device();
    vulkan.allocate_memory();
    CHECK_EQ(vulkan.context(device).quota, 22u);
    CHECK(vulkan.context(device).commands == std::vector<std::string>({"object c9c0", "inter-SM"}));
    CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
    CHECK_EQ(process.status().quota, 0u);
}

// ---- While the program runs ----

TEST(partitioning_can_be_switched_on_while_the_program_runs) {
    Renderer renderer;
    Process &process = renderer.process;
    CHECK_EQ(process.status().partition, CULKAN_OFF);
    CHECK_EQ(process.kernel.leftovers(), "");

    CHECK_EQ(process.session.set_quota(100), 53);
    CHECK_EQ(process.status().partition, CULKAN_WAITING);
    process.kernel.run_gpu();
    CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
    CHECK_EQ(renderer.context().quota, 53u);
    CHECK_EQ(renderer.context().mode, CULKAN_INTER_SM);
    CHECK_EQ(count(renderer.context().commands, "inter-SM"), 1);
}

TEST(the_log_can_list_every_send) {
    Renderer         renderer;
    const LogCapture log(LogLevel::Debug);
    renderer.process.session.set_quota(20);
    renderer.process.session.set_quota(31);

    char context[12];
    std::snprintf(context, sizeof context, "0x%x", renderer.device.group);
    const std::string in_the_context = std::string(" in the graphics context ") + context;
    CHECK_EQ(log.text(), "culkan: opened Culkan's channel" + in_the_context + "\n" +
                             "culkan: send 1" + in_the_context + ": quota 20 and the mode\n" +
                             "culkan: send 2" + in_the_context + ": quota 31\n");
}

TEST(the_status_waits_until_the_gpu_has_carried_out_the_current_setting) {
    Process    process(with_quota(20));
    FakeVulkan vulkan(process);
    CHECK_EQ(process.status().partition, CULKAN_WAITING);
    vulkan.create_device();
    CHECK_EQ(process.status().partition, CULKAN_ACTIVE);

    for (const auto &change : {+[](Session &s) { return s.set_quota(30); },
                               +[](Session &s) { return s.set_cap(CULKAN_CAP_ALWAYS); },
                               +[](Session &s) { return s.set_mode(CULKAN_INTRA_SM); }}) {
        change(process.session);
        CHECK_EQ(process.status().partition, CULKAN_WAITING);
        process.kernel.run_gpu();
        CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
        change(process.session); // Sending the same again does not change the answer.
        CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
        process.kernel.run_gpu();
    }
}

TEST(the_cap_can_count_all_the_time) {
    Renderer renderer;
    renderer.process.session.set_quota(20);
    renderer.process.session.set_cap(CULKAN_CAP_ALWAYS);
    renderer.process.kernel.run_gpu();
    CHECK_EQ(renderer.context().cap, CULKAN_CAP_ALWAYS);
    CHECK_EQ(renderer.context().quota, 20u);
}

TEST(the_quota_is_sent_whenever_vulkan_allocates_or_maps_memory) {
    Process    process(with_quota(20));
    FakeVulkan vulkan(process);
    const auto device = vulkan.create_device();
    const auto sends  = [&] { return count(vulkan.context(device).commands, "quota 20"); };
    const long before = sends();
    vulkan.allocate_memory(); // This is three calls: for memory, for addresses, and for mapping it.
    CHECK_EQ(sends(), before + 3);

    // If the GPU does not get to it, two sends are enough, no matter how much memory follows.
    process.kernel.gpu_hangs = true;
    for (int i = 0; i < 100; i++) vulkan.allocate_memory();
    process.kernel.gpu_hangs = false;
    process.kernel.run_gpu();
    CHECK_EQ(sends(), before + 5);
}

TEST(a_question_about_memory_does_not_bring_the_quota) {
    Renderer renderer;
    renderer.process.session.set_quota(20);
    renderer.process.kernel.run_gpu();
    const size_t       commands = renderer.context().commands.size();
    AllocateMemoryArgs question{};
    question.client   = renderer.vulkan.client();
    question.function = 27; // NVOS32_FUNCTION_INFO
    CHECK_EQ(renderer.vulkan.call_rm(question), 0);
    CHECK_EQ(renderer.context().commands.size(), commands);
}

TEST(the_quota_is_sent_again_if_vulkan_replaces_it_before_the_gpu_has_finished_a_send) {
    Process    process(with_quota(20));
    FakeVulkan vulkan(process);
    const auto device = vulkan.create_device();

    process.kernel.gpu_stays_in_send = true;
    process.session.set_quota(30);
    process.kernel.run_gpu();
    CHECK_EQ(vulkan.context(device).quota, 30u);
    process.kernel.change_context(vulkan.client(), device.group,
                                  [](FakeContext &context) { context.quota = 22; });
    vulkan.allocate_memory();
    process.kernel.gpu_stays_in_send = false;
    process.kernel.run_gpu();
    CHECK_EQ(vulkan.context(device).quota, 30u);
}

TEST(a_new_quota_does_not_wait_for_an_earlier_one) {
    Renderer renderer;
    renderer.process.kernel.gpu_hangs = true;
    for (const unsigned quota : {20u, 30u, 20u}) renderer.process.session.set_quota(quota);
    renderer.process.kernel.gpu_hangs = false;
    renderer.process.kernel.run_gpu();
    CHECK(renderer.context().commands ==
          std::vector<std::string>({"object c9c0", "inter-SM", "quota 20", "quota 30", "quota 20"}));
}

TEST(the_quota_is_sent_when_cuda_starts) {
    Process    process(with_quota(20));
    FakeVulkan vulkan(process);
    const auto device = vulkan.create_device();
    FakeCuda   cuda(process);
    CHECK_EQ(vulkan.context(device).quota, 22u);
    CHECK(cuda.create_context().works);
    CHECK_EQ(vulkan.context(device).quota, 20u);
}

// ---- The mode ----

TEST(the_mode_comes_after_the_one_that_vulkans_driver_selects) {
    for (const culkan_mode_t mode : {CULKAN_INTRA_SM, CULKAN_INTER_SM}) {
        for (const bool from_the_start : {true, false}) {
            for (const bool driver_knows : {true, false}) {
                Process process;
                if (!driver_knows) process.kernel.environment.clear();
                if (from_the_start) process.session.set_mode(mode);
                FakeVulkan vulkan(process);
                auto       device = vulkan.create_device({.async_queues = 2});
                if (!from_the_start) process.session.set_mode(mode);

                FakeCuda cuda(process);
                CHECK(cuda.create_context().works);
                CHECK_EQ(vulkan.context(device).mode, mode);
                for (size_t queue = 0; queue < 2; queue++) {
                    vulkan.start_queue(device, queue);
                    CHECK_EQ(vulkan.context(device).mode, mode);
                }
            }
        }
    }
}

TEST(a_quota_does_not_bring_the_mode_again) {
    Process    process(with_quota(20));
    FakeVulkan vulkan(process);
    const auto device = vulkan.create_device();
    for (unsigned quota = 1; quota <= 50; quota++) process.session.set_quota(quota);
    process.session.set_mode(CULKAN_INTRA_SM);
    vulkan.allocate_memory();
    process.session.set_mode(CULKAN_INTRA_SM);
    process.session.set_mode(CULKAN_INTER_SM);
    vulkan.allocate_memory();
    CHECK_EQ(count(vulkan.context(device).commands, "intra-SM"), 1);
    CHECK_EQ(count(vulkan.context(device).commands, "inter-SM"), 2); // the first is from the start
    CHECK_EQ(vulkan.context(device).mode, CULKAN_INTER_SM);
}

TEST(the_mode_is_sent_again_after_a_queue_has_started) {
    Renderer renderer({.async_queues = 3});
    renderer.process.session.set_quota(20);
    renderer.process.kernel.run_gpu();
    for (size_t queue = 0; queue < 3; queue++) {
        renderer.vulkan.start_queue(renderer.device, queue);
        CHECK_EQ(renderer.context().mode, CULKAN_INTER_SM);
        CHECK_EQ(count(renderer.context().commands, "inter-SM"), 2 + static_cast<long>(queue));
    }
}

TEST(the_mode_is_sent_again_if_a_queue_starts_before_the_gpu_has_finished_a_send) {
    for (const bool another_send_is_waiting : {false, true}) {
        Renderer renderer;
        Process &process = renderer.process;
        process.session.set_quota(20);
        process.session.set_mode(CULKAN_INTRA_SM);
        process.kernel.run_gpu();

        process.kernel.gpu_stays_in_send = true;
        process.session.set_mode(CULKAN_INTER_SM);
        process.kernel.run_gpu();
        CHECK_EQ(renderer.context().mode, CULKAN_INTER_SM);
        if (another_send_is_waiting) renderer.vulkan.allocate_memory();
        renderer.vulkan.start_queue(renderer.device); // This selects the other mode.
        process.kernel.gpu_stays_in_send = false;
        process.kernel.run_gpu();
        CHECK_EQ(renderer.context().mode, CULKAN_INTER_SM);
    }
}

TEST(memory_that_the_program_uses_later_does_not_bring_the_mode_again) {
    Renderer renderer;
    renderer.process.session.set_quota(20);
    renderer.vulkan.start_queue(renderer.device); // This does, once.
    for (int i = 0; i < 20; i++) { // Some of this gets the handles of what the driver has freed.
        const Handle first  = renderer.vulkan.allocate_memory();
        const Handle second = renderer.vulkan.allocate_memory();
        renderer.vulkan.free_memory(first);
        renderer.vulkan.free_memory(second);
    }
    const Handle memory = renderer.vulkan.allocate_memory();
    CHECK(renderer.vulkan.create(renderer.device.channels[1], 0xbeec90ff, 0xc9c0)); // for compute
    renderer.vulkan.free_memory(memory);
    CHECK_EQ(count(renderer.context().commands, "inter-SM"), 1 + 1);
}

TEST(a_queue_never_has_very_much_memory) {
    // Culkan would have to remember all of it, although it is not for the start of a queue.
    Renderer renderer({.more_memory = 300});
    renderer.process.session.set_quota(20);
    renderer.process.kernel.run_gpu();
    renderer.vulkan.start_queue(renderer.device);
    CHECK_EQ(count(renderer.context().commands, "inter-SM"), 1);
}

// ---- Several contexts and GPUs ----

TEST(each_vulkan_device_gets_the_quota) {
    Process    process(with_quota(20));
    FakeVulkan vulkan(process);
    FakeVulkan other(process);
    const auto first  = vulkan.create_device();
    const auto second = vulkan.create_device();
    const auto third  = other.create_device();
    process.session.set_quota(30);
    CHECK_EQ(process.status().partition, CULKAN_WAITING);
    process.kernel.run_gpu();
    CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
    CHECK_EQ(vulkan.context(first).quota, 30u);
    CHECK_EQ(vulkan.context(second).quota, 30u);
    CHECK_EQ(other.context(third).quota, 30u);

    vulkan.destroy_device(first);
    other.destroy_device(third);
    process.session.set_quota(40);
    process.kernel.run_gpu();
    CHECK_EQ(vulkan.context(second).quota, 40u);
    CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
    vulkan.destroy_device(second);
    CHECK_EQ(process.status().partition, CULKAN_WAITING);
    CHECK_EQ(process.kernel.leftovers(), "");
}

TEST(partitioning_is_only_active_if_all_contexts_have_the_setting) {
    Process    process(with_quota(20));
    FakeVulkan vulkan(process);
    const auto first = vulkan.create_device();
    vulkan.create_device();
    const auto set_busy = [&](bool busy) {
        process.kernel.change_context(vulkan.client(), first.group,
                                      [=](FakeContext &context) { context.is_busy = busy; });
    };
    set_busy(true);
    process.session.set_quota(30);
    process.kernel.run_gpu();
    CHECK_EQ(process.status().partition, CULKAN_WAITING);
    set_busy(false);
    process.kernel.run_gpu();
    CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
}

TEST(each_gpu_follows_the_request_as_far_as_it_can) {
    // The file system numbers these GPUs in another order than the driver.
    FakeGpu large;
    large.minor = 1;
    FakeGpu small;
    small.architecture   = 0x160; // Turing
    small.implementation = 0x4;
    small.tpcs           = {6, 6, 6};
    small.minor          = 0;
    small.bus            = 9;
    Process process(with_quota(40));
    process.kernel.gpus = {large, small};
    FakeVulkan on_the_first(process, 0);
    FakeVulkan on_the_second(process, 1);
    const auto first  = on_the_first.create_device();
    const auto second = on_the_second.create_device();
    on_the_first.allocate_memory();
    on_the_second.allocate_memory();
    CHECK_EQ(on_the_first.context(first).quota, 40u);
    CHECK_EQ(on_the_second.context(second).quota, 15u);
    CHECK_EQ(process.status(0).quota, 40u);
    CHECK_EQ(process.status(1).quota, 15u);
    CHECK_EQ(process.status(1).partition, CULKAN_ACTIVE);
}

// ---- When the GPU is slow, or stops ----

TEST(the_gpu_is_quiet_while_vulkan_changes_a_context) {
    Process    process(with_quota(20));
    FakeVulkan vulkan(process);
    const auto device = vulkan.create_device();
    process.kernel.start_gpu();
    for (unsigned i = 0; i < 100; i++) { // The kernel complains if a send is still waiting.
        process.session.set_quota(20 + i % 10);
        CHECK(vulkan.save_depth_culling(device.channels[0]));
    }
}

TEST(a_channel_is_only_removed_when_the_gpu_has_finished_with_it) {
    Process process(with_quota(20));
    process.kernel.start_gpu();
    FakeVulkan vulkan(process);
    for (unsigned i = 0; i < 50; i++) { // The kernel complains if a send is still waiting.
        const auto device = vulkan.create_device();
        process.session.set_quota(20 + i % 10);
        vulkan.destroy_device(device);
    }
    CHECK_EQ(process.kernel.leftovers(), "");
}

TEST(more_can_be_sent_than_there_is_room_for) {
    Renderer renderer;
    renderer.process.kernel.start_gpu();
    std::vector<std::string> expected = {"object c9c0", "inter-SM"};
    for (unsigned i = 0; i < 1000; i++) {
        renderer.process.session.set_quota(1 + i % 50);
        expected.push_back("quota " + std::to_string(1 + i % 50));
    }
    while (renderer.process.status().partition != CULKAN_ACTIVE) std::this_thread::yield();
    CHECK(renderer.context().commands == expected);
}

TEST(a_gpu_that_stops_is_reported_and_does_not_hold_up_the_program) {
    Renderer renderer;
    Process &process = renderer.process;
    process.session.set_quota(20);
    process.kernel.run_gpu();
    process.kernel.gpu_hangs = true;
    process.session.set_quota(30);
    CHECK_EQ(process.status().partition, CULKAN_WAITING);

    LogCapture log(LogLevel::Error);
    using Clock      = std::chrono::steady_clock;
    const auto start = Clock::now();
    for (int i = 0; i < 100; i++)
        CHECK(renderer.vulkan.save_depth_culling(renderer.device.channels[0]));
    for (unsigned i = 0; i < 1000; i++) process.session.set_quota(1 + i % 50);
    CHECK(Clock::now() - start < std::chrono::seconds(3));
    CHECK_EQ(log.text(), "culkan: the GPU does not run Culkan's commands\n");
    CHECK_EQ(process.status().partition, CULKAN_INACTIVE);
    CHECK_EQ(process.status().partition_reason, CULKAN_GPU_NOT_RESPONDING);

    // Perhaps it was only busy.
    process.kernel.gpu_hangs = false;
    process.kernel.run_gpu();
    CHECK_EQ(process.status().partition, CULKAN_WAITING); // There was no room for the last quota.
    renderer.vulkan.allocate_memory();
    CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
    CHECK_EQ(renderer.context().quota, 50u);
}

TEST(a_gpu_that_stops_is_noticed_even_if_new_settings_keep_coming) {
    Renderer renderer;
    renderer.process.kernel.gpu_hangs = true;
    for (unsigned quota = 1; quota <= 24; quota++) { // for 1.2 seconds
        renderer.process.session.set_quota(quota);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    CHECK_EQ(renderer.process.status().partition_reason, CULKAN_GPU_NOT_RESPONDING);
}

TEST(nothing_is_sent_after_vulkan_has_freed_the_switch_buffer) {
    Renderer renderer;
    renderer.process.session.set_quota(20);
    renderer.process.kernel.run_gpu();
    for (const Handle memory : renderer.device.memory) renderer.vulkan.free_memory(memory);
    CHECK_EQ(renderer.process.kernel.leftovers(), "");
    renderer.process.session.set_quota(30); // The GPU complains if it finds something to do.
    renderer.process.kernel.run_gpu();
    CHECK_EQ(renderer.process.status().partition, CULKAN_WAITING);
}

// ---- The channel by itself ----

// Where the backend would open its channel. It has none here, because partitioning is off.
RmOwnChannel::Place place_for(const Renderer &renderer) {
    return {.client        = {renderer.vulkan.file(), renderer.vulkan.client()},
            .device        = 0xbeef0003,
            .subdevice     = 0xbeef0004,
            .group         = renderer.device.group,
            .address_space = 0xbeef0300,
            .channel_type  = 0xc56f,
            .compute_type  = 0xc9c0,
            .doorbell_type = 0xc361,
            .gpu_file      = "/dev/nvidia0",
            .gpu           = {64, 11}};
}

TEST(the_log_warns_if_the_gpu_does_not_get_to_the_macro_engine) {
    Renderer         renderer;
    FakeKernel      &kernel = renderer.process.kernel;
    const Calls      calls(kernel);
    const Partition  off(std::nullopt, CULKAN_CAP_BESIDE_GRAPHICS);
    const LogCapture log(LogLevel::Error);
    RmOwnChannel     channel(place_for(renderer), calls, off);
    kernel.gpu_hangs = true;
    channel.take_macro_engine();
    CHECK(log.contains("the GPU may fault if Vulkan uses async compute there again"));
    channel.close();
}

TEST(the_log_warns_if_there_is_no_channel_to_move_the_macro_engine) {
    Renderer         renderer;
    FakeKernel      &kernel = renderer.process.kernel;
    const Calls      calls(kernel);
    const Partition  off(std::nullopt, CULKAN_CAP_BESIDE_GRAPHICS);
    const LogCapture log(LogLevel::Error);
    RmOwnChannel     channel(place_for(renderer), calls, off);
    kernel.refuse = [](unsigned long number, uint32_t type) {
        return number == CreateArgs::kNumber && type == kSystemMemory;
    };
    channel.take_macro_engine();
    CHECK(log.contains("the GPU may fault if Vulkan uses async compute there again"));
    CHECK_EQ(kernel.leftovers(), "");
}

// One thread can still be about to use a channel when another one closes it.
TEST(a_closed_channel_does_nothing_any_more) {
    Renderer        renderer;
    FakeKernel     &kernel = renderer.process.kernel;
    const Calls     calls(kernel);
    const Partition partition(20, CULKAN_CAP_BESIDE_GRAPHICS);
    RmOwnChannel    channel(place_for(renderer), calls, partition);
    channel.send();
    kernel.run_gpu();
    CHECK_EQ(channel.status().state, CULKAN_ACTIVE);
    channel.close();
    CHECK_EQ(kernel.leftovers(), "");

    const size_t own_calls = kernel.own_calls.size();
    channel.send();
    channel.send_with_mode();
    channel.take_macro_engine();
    channel.keep_quiet();
    channel.close();
    CHECK_EQ(kernel.own_calls.size(), own_calls);
    CHECK_EQ(channel.status().state, CULKAN_WAITING);
}

TEST(a_context_can_be_closed_while_the_gpu_does_not_respond) {
    Renderer renderer;
    renderer.process.kernel.gpu_hangs = true;
    renderer.process.session.set_quota(20);
    renderer.vulkan.destroy_device(renderer.device);
    CHECK_EQ(renderer.process.kernel.leftovers(), "");
}

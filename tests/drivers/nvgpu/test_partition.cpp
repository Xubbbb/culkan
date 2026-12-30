// Culkan's own channel: when it opens and closes, what it sends, and what happens if that fails.
#include "log_capture.h"
#include "process.h"
#include "test.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

using namespace culkan;
using namespace culkan::nvgpu;
using namespace test;
using namespace std::chrono_literals;
using Vulkan      = FakeProgram::Vulkan;
using Cuda        = FakeProgram::Cuda;
using SelectsMode = FakeProgram::SelectsMode;

namespace {

constexpr uint32_t kQuotaOfVulkan = beside_graphics(FakeProgram::kQuotaOfVulkan);

// How often has Culkan given commands to the GPU, or tried to?
int sends(Process &p) { return p.nvgpu.count_calls_of_culkan(kSubmit); }

FakeNvgpu::Channel *our_channel(Process &p, const Vulkan &vulkan) {
    return p.nvgpu.channel_of_culkan(*p.nvgpu.group(vulkan.group));
}

// After this, Vulkan's channels are not new any more.
void render_for_a_while(Process &p, Vulkan &vulkan) {
    for (int i = 0; i < 100; i++)
        for (const auto &channels : {vulkan.graphics, vulkan.async_compute})
            for (const int channel : channels) p.program.use(vulkan, channel);
}

// The GPU has something long to do, and finishes it in a moment.
std::jthread keep_gpu_busy_for_a_moment(Process &p) {
    p.nvgpu.set_busy(true);
    return std::jthread([&p] {
        std::this_thread::sleep_for(20ms);
        p.nvgpu.set_busy(false);
    });
}

} // namespace

// ---- Opening ----

TEST(vulkans_context_gets_a_channel_for_the_quota) {
    Process      p({.quota = 3});
    const Vulkan vulkan = p.program.create_vulkan_device();
    const auto   group  = p.nvgpu.group(vulkan.group);
    CHECK_EQ(p.status().partition, CULKAN_ACTIVE);
    CHECK_EQ(p.status().quota, 3u);
    CHECK_EQ(group->mode, kInterSm);

    const auto *ours = our_channel(p, vulkan);
    CHECK(ours);
    CHECK(ours->subcontext != kGraphicsSubcontext);
    for (const FakeNvgpu::Channel *other : group->channels)
        CHECK(other == ours || other->subcontext != ours->subcontext);
    CHECK(!ours->watchdog); // It would reset the whole group while a mode waits for a long kernel.
    for (const int other : vulkan.small_groups)
        CHECK(!p.nvgpu.channel_of_culkan(*p.nvgpu.group(other)));
}

TEST(nothing_is_sent_while_partitioning_is_off) {
    Process p;
    p.session.set_cap(CULKAN_CAP_ALWAYS); // This alone does not switch it on.
    Vulkan vulkan = p.program.create_vulkan_device();
    p.program.render(vulkan);
    p.program.use_async_compute(vulkan);
    p.program.create_cuda_context();
    CHECK(!our_channel(p, vulkan));
    CHECK_EQ(sends(p), 0);
    CHECK_EQ(p.nvgpu.group(vulkan.group)->quota, kQuotaOfVulkan);
    CHECK_EQ(p.status().partition, CULKAN_OFF);
}

TEST(partitioning_can_be_switched_on_at_any_time) {
    for (const int moment : {0, 1, 2}) {
        Process    p;
        const auto switch_on = [&](int now) {
            if (now == moment) CHECK_EQ(p.session.set_quota(3), 3);
        };
        switch_on(0);
        const Vulkan vulkan = p.program.create_vulkan_device();
        switch_on(1);
        p.program.create_cuda_context();
        switch_on(2);
        CHECK_EQ(p.nvgpu.group(vulkan.group)->quota, beside_graphics(3));
        CHECK_EQ(p.nvgpu.group(vulkan.group)->mode, kInterSm);
        CHECK_EQ(p.status().partition, CULKAN_ACTIVE);
        CHECK_EQ(p.status().channels, 8u);
    }
}

TEST(partitioning_works_without_sharing) {
    Process p({.share = false, .quota = 3});
    Vulkan  vulkan = p.program.create_vulkan_device();
    p.program.render(vulkan);
    const Cuda cuda = p.program.create_cuda_context();
    CHECK_EQ(p.nvgpu.group(vulkan.group)->quota, beside_graphics(3));
    CHECK_EQ(p.status().partition, CULKAN_ACTIVE);
    CHECK_EQ(p.nvgpu.group(cuda.group)->channels.size(), 8u);
}

TEST(every_vulkan_device_gets_the_quota) {
    Process      p({.quota = 3});
    const Vulkan first  = p.program.create_vulkan_device();
    const Vulkan second = p.program.create_vulkan_device();
    p.session.set_quota(5);
    CHECK_EQ(p.nvgpu.group(first.group)->quota, beside_graphics(5));
    CHECK_EQ(p.nvgpu.group(second.group)->quota, beside_graphics(5));
    CHECK_EQ(p.status().partition, CULKAN_ACTIVE);

    // The status tells if this did not work for all of them.
    for (const Vulkan &slower : {first, second}) {
        our_channel(p, slower)->ring_is_full = true;
        p.session.set_quota(4);
        CHECK_EQ(p.status().partition, CULKAN_WAITING);
        our_channel(p, slower)->ring_is_full = false;
        CHECK_EQ(p.status().partition, CULKAN_ACTIVE);
        p.session.set_quota(5);
    }
    our_channel(p, second)->accepts_nothing = true;
    p.session.set_quota(4);
    CHECK_EQ(p.status().partition, CULKAN_INACTIVE);
    CHECK_EQ(p.nvgpu.group(first.group)->quota, beside_graphics(4));
}

TEST(both_versions_of_nvmap_give_us_memory) {
    for (const bool knows_nodes : {false, true}) {
        Process p({.quota = 3}, [&](FakeNvgpu &nvgpu) { nvgpu.nvmap_knows_nodes = knows_nodes; });
        p.program.create_vulkan_device();
        CHECK_EQ(p.status().partition, CULKAN_ACTIVE);
    }
}

// ---- Sending ----

TEST(the_quota_is_sent_again_after_vulkans_driver_has_reset_it) {
    Process    p({.quota = 3});
    Vulkan     vulkan = p.program.create_vulkan_device();
    const auto group  = p.nvgpu.group(vulkan.group);
    CHECK_EQ(group->quota, beside_graphics(3)); // The driver has reset it for every queue.

    // The GPU can also run our commands before those of the driver. Then Vulkan's next submission helps.
    group->quota = kQuotaOfVulkan;
    p.program.render(vulkan);
    CHECK_EQ(group->quota, beside_graphics(3));
}

TEST(the_quota_is_sent_again_even_if_the_gpu_is_just_finishing_an_earlier_send) {
    Process    p({.quota = 3});
    Vulkan     vulkan = p.program.create_vulkan_device();
    const auto group  = p.nvgpu.group(vulkan.group);
    p.nvgpu.writes_semaphores = false;
    p.program.render(vulkan); // The GPU has set our quota, but we do not know that yet.
    CHECK_EQ(group->quota, beside_graphics(3));
    group->quota = kQuotaOfVulkan; // Vulkan's driver resets it.
    p.program.render(vulkan);
    CHECK_EQ(group->quota, beside_graphics(3));
}

TEST(the_quota_is_sent_again_when_cudas_channels_start) {
    Process      p({.quota = 3});
    const Vulkan vulkan = p.program.create_vulkan_device();
    const int    before = sends(p);
    p.program.create_cuda_context();
    CHECK_EQ(p.nvgpu.group(vulkan.group)->quota, beside_graphics(3));
    CHECK_EQ(sends(p), before + 8);
}

TEST(a_new_setting_reaches_the_gpu_at_once) {
    Process      p({.quota = 3});
    const Vulkan vulkan = p.program.create_vulkan_device();
    const auto   group  = p.nvgpu.group(vulkan.group);
    CHECK_EQ(p.session.set_quota(5), 5);
    CHECK_EQ(group->quota, beside_graphics(5));
    CHECK_EQ(p.session.set_quota(100), 6); // Each of the two GPCs keeps a TPC for graphics.
    CHECK_EQ(group->quota, beside_graphics(6));
    p.session.set_cap(CULKAN_CAP_ALWAYS);
    CHECK_EQ(group->quota, 6u);
    p.session.set_mode(CULKAN_INTRA_SM);
    CHECK_EQ(group->mode, kIntraSm);
    CHECK_EQ(p.status().partition, CULKAN_ACTIVE);
}

TEST(the_mode_is_only_sent_when_it_changes) {
    Process    p({.quota = 3});
    Vulkan     vulkan = p.program.create_vulkan_device();
    const auto group  = p.nvgpu.group(vulkan.group);
    render_for_a_while(p, vulkan);
    const int before = group->mode_changes;
    for (unsigned i = 0; i < 100; i++) {
        p.session.set_quota(1 + i % 6);
        p.program.render(vulkan);
    }
    CHECK_EQ(group->mode_changes, before);
    p.session.set_mode(CULKAN_INTRA_SM);
    p.session.set_mode(CULKAN_INTRA_SM);
    CHECK_EQ(group->mode_changes, before + 1);
}

TEST(a_mode_can_be_selected_without_a_quota) {
    Process p;
    p.session.set_mode(CULKAN_INTER_SM);
    Vulkan vulkan = p.program.create_vulkan_device();
    p.program.render(vulkan);
    CHECK_EQ(p.nvgpu.group(vulkan.group)->mode, kInterSm);
    CHECK_EQ(p.nvgpu.group(vulkan.group)->quota, kQuotaOfVulkan);
    CHECK_EQ(p.status().partition, CULKAN_ACTIVE);
}

// ---- The mode that Vulkan's driver selects ----

TEST(vulkans_driver_is_asked_to_stay_in_inter_sm_mode) {
    CHECK_EQ(Process().nvgpu.environment["__GL_B9397F2F"], "0");
    CHECK_EQ(Process({.share = false, .quota = 3}).nvgpu.environment["__GL_B9397F2F"], "0");

    Process p({.share = false});
    p.program.create_vulkan_device();
    CHECK(!p.nvgpu.environment.contains("__GL_B9397F2F"));
    p.session.set_quota(3); // It may not be too late, because the next Vulkan instance reads it.
    CHECK_EQ(p.nvgpu.environment["__GL_B9397F2F"], "0");
}

// In intra-SM mode, graphics could leave nothing for CUDA.
TEST(async_compute_does_not_change_the_mode_while_cuda_shares) {
    for (const SelectsMode when : {SelectsMode::AtCreation, SelectsMode::AtFirstUse}) {
        Process p;
        p.program.selects_mode = when;
        Vulkan vulkan          = p.program.create_vulkan_device();
        p.program.create_cuda_context();
        p.program.use_async_compute(vulkan);
        CHECK_EQ(p.nvgpu.group(vulkan.group)->mode, kInterSm);
        CHECK_EQ(sends(p), 0); // Nobody has switched partitioning on.
    }
}

TEST(our_mode_comes_after_the_one_that_vulkans_driver_selects) {
    const auto check = [](culkan_mode_t mode, bool from_the_start, bool driver_knows, SelectsMode when) {
        Process p;
        if (!driver_knows) p.nvgpu.environment.erase("__GL_B9397F2F");
        p.program.selects_mode = when;
        if (from_the_start) p.session.set_mode(mode);
        Vulkan     vulkan = p.program.create_vulkan_device();
        const auto group  = p.nvgpu.group(vulkan.group);
        if (!from_the_start) p.session.set_mode(mode);

        const uint32_t expected = mode == CULKAN_INTER_SM ? kInterSm : kIntraSm;
        CHECK_EQ(group->mode, expected);
        for (const auto &channels : {vulkan.graphics, vulkan.async_compute}) {
            for (const int channel : channels) {
                p.program.use(vulkan, channel);
                CHECK_EQ(group->mode, expected);
            }
        }
    };
    for (const culkan_mode_t mode : {CULKAN_INTRA_SM, CULKAN_INTER_SM})
        for (const bool from_the_start : {true, false})
            for (const bool driver_knows : {true, false})
                for (const SelectsMode when : {SelectsMode::AtCreation, SelectsMode::AtFirstUse})
                    check(mode, from_the_start, driver_knows, when);
}

TEST(our_mode_comes_back_at_once_when_the_program_starts_to_use_async_compute) {
    // Before that, the driver submits commands of its own. Nobody knows how often.
    for (int earlier_ones = 0; earlier_ones < 14; earlier_ones++) {
        Process p({.quota = 3});
        p.nvgpu.environment.erase("__GL_B9397F2F"); // The driver has not seen it.
        p.program.selects_mode = SelectsMode::Never;
        Vulkan     vulkan = p.program.create_vulkan_device(); // This also submits twice.
        const auto group  = p.nvgpu.group(vulkan.group);
        for (int i = 0; i < 1000; i++) p.program.render(vulkan);
        for (int i = 0; i < earlier_ones; i++) p.program.use_async_compute(vulkan);

        p.program.selects_mode = SelectsMode::AtFirstUse;
        vulkan.used.clear();
        p.program.use_async_compute(vulkan);
        CHECK_EQ(group->mode, kInterSm);
    }
}

TEST(our_mode_comes_back_even_if_the_gpu_runs_it_first) {
    // Vulkan's driver changes the mode with the program's first async compute work. The GPU takes the channels in
    // any order, so our commands can be too early.
    Process p({.share = false});
    p.program.selects_mode = SelectsMode::AtFirstUse;
    Vulkan     vulkan = p.program.create_vulkan_device();
    const auto group  = p.nvgpu.group(vulkan.group);
    for (int i = 0; i < 100; i++) p.program.render(vulkan);
    p.session.set_quota(3);
    p.nvgpu.set_busy(true);
    p.program.use_async_compute(vulkan);
    p.nvgpu.set_busy(false);
    CHECK_EQ(group->mode, kIntraSm);
    p.program.render(vulkan);
    CHECK_EQ(group->mode, kInterSm);
}

TEST(our_mode_is_not_selected_again_and_again) {
    Process    p({.quota = 3});
    Vulkan     vulkan = p.program.create_vulkan_device();
    const auto group  = p.nvgpu.group(vulkan.group);
    render_for_a_while(p, vulkan);
    group->mode_changes = 0;
    render_for_a_while(p, vulkan);
    CHECK_EQ(group->mode_changes, 0);

    p.session.set_mode(CULKAN_INTRA_SM);
    render_for_a_while(p, vulkan);
    CHECK_EQ(group->mode_changes, 1);
}

TEST(channels_of_the_program_only_get_commands_from_the_program) {
    Process     p({.quota = 3});
    Vulkan      vulkan = p.program.create_vulkan_device();
    const Cuda  cuda   = p.program.create_cuda_context();
    const auto *ours   = our_channel(p, vulkan);
    render_for_a_while(p, vulkan);
    p.program.submit_something(cuda.channels.front(), cuda.address_space);
    CHECK(sends(p) > 0);
    for (const FakeNvgpu::Call &call : p.nvgpu.calls_of_culkan)
        CHECK(call.request != kSubmit || p.nvgpu.channel(call.file).get() == ours);
}

TEST(a_mode_that_the_program_selects_later_is_not_undone) {
    Process    p({.quota = 3});
    Vulkan     vulkan = p.program.create_vulkan_device();
    const auto group  = p.nvgpu.group(vulkan.group);

    // The old mode is still being repeated when the program selects the new one.
    p.nvgpu.set_busy(true);
    p.program.use_async_compute(vulkan);
    p.session.set_mode(CULKAN_INTRA_SM);
    p.program.use_async_compute(vulkan);
    p.nvgpu.set_busy(false);
    CHECK_EQ(group->mode, kIntraSm);
}

TEST(nothing_is_repeated_if_the_driver_refuses_vulkans_commands) {
    Process      p({.quota = 3});
    const Vulkan vulkan = p.program.create_vulkan_device();
    const int    before = sends(p);
    SubmitArgs   args{0, 1, 0, {}};
    p.nvgpu.channel(vulkan.async_compute.front())->ring_is_full = true;
    CHECK_EQ(p.program.try_call(vulkan.async_compute.front(), kSubmit, &args), EAGAIN);
    CHECK_EQ(sends(p), before);
}

// ---- When the GPU is busy ----

TEST(the_status_waits_for_the_gpu) {
    Process p({.quota = 3});
    Vulkan  vulkan = p.program.create_vulkan_device();
    p.nvgpu.set_busy(true);
    p.session.set_quota(5);
    CHECK_EQ(p.status().partition, CULKAN_WAITING);
    p.nvgpu.set_busy(false);
    CHECK_EQ(p.status().partition, CULKAN_ACTIVE);

    // Repeating the setting does not make a difference.
    p.nvgpu.set_busy(true);
    p.program.render(vulkan);
    CHECK_EQ(p.status().partition, CULKAN_ACTIVE);
    p.nvgpu.set_busy(false);
}

TEST(settings_that_wait_for_the_gpu_do_not_replace_each_other) {
    Process      p({.quota = 3});
    const Vulkan vulkan = p.program.create_vulkan_device();
    p.nvgpu.set_busy(true);
    const int before = sends(p);

    // Each of these says something else. The last two do not repeat the mode, so it must not get lost.
    p.session.set_mode(CULKAN_INTRA_SM);
    p.session.set_cap(CULKAN_CAP_ALWAYS);
    p.session.set_quota(5);
    CHECK_EQ(sends(p), before + 3);
    p.nvgpu.set_busy(false);
    CHECK_EQ(p.nvgpu.group(vulkan.group)->quota, 5u);
    CHECK_EQ(p.nvgpu.group(vulkan.group)->mode, kIntraSm);
}

TEST(the_last_setting_arrives_even_if_there_was_no_room_for_it) {
    Process    p({.quota = 3});
    Vulkan     vulkan = p.program.create_vulkan_device();
    const auto group  = p.nvgpu.group(vulkan.group);
    render_for_a_while(p, vulkan);
    for (const bool ring_is_full : {false, true}) {
        // Either all our slots are taken, or the driver has no room in the channel's ring.
        our_channel(p, vulkan)->ring_is_full = ring_is_full;
        p.nvgpu.set_busy(true);
        const auto start = std::chrono::steady_clock::now();
        for (unsigned i = 0; i < 1000; i++) p.session.set_quota(1 + i % 5);
        p.session.set_quota(6);
        CHECK(std::chrono::steady_clock::now() - start < 500ms); // Nobody waits for the GPU.
        CHECK_EQ(p.status().partition, CULKAN_WAITING);
        p.nvgpu.set_busy(false);
        CHECK(group->quota != beside_graphics(6));

        our_channel(p, vulkan)->ring_is_full = false;
        if (ring_is_full) p.program.render(vulkan); // Any of these is an occasion to send it.
        else p.status();
        CHECK_EQ(group->quota, beside_graphics(6));
        CHECK_EQ(p.status().partition, CULKAN_ACTIVE);
        p.session.set_quota(3);
    }
}

TEST(the_status_says_if_the_gpu_does_not_respond) {
    Process p({.quota = 3}), other({.quota = 3});
    p.program.create_vulkan_device();
    p.nvgpu.set_busy(true);
    p.session.set_quota(5);
    our_channel(other, other.program.create_vulkan_device())->ring_is_full = true;
    other.session.set_quota(5);
    std::this_thread::sleep_for(1100ms);
    CHECK_EQ(p.status().partition, CULKAN_INACTIVE);
    CHECK_EQ(p.status().partition_reason, CULKAN_GPU_NOT_RESPONDING);
    CHECK_EQ(other.status().partition, CULKAN_WAITING); // This GPU has run everything that it got.

    p.nvgpu.set_busy(false); // It was only a very long kernel.
    CHECK_EQ(p.status().partition, CULKAN_ACTIVE);
    CHECK_EQ(p.status().partition_reason, CULKAN_NO_REASON);

    p.nvgpu.set_busy(true); // Every send has its own second.
    p.session.set_quota(4);
    CHECK_EQ(p.status().partition, CULKAN_WAITING);
    p.nvgpu.set_busy(false);
}

TEST(a_channel_that_the_driver_has_stopped_is_not_used_any_more) {
    Process p({.quota = 3});
    Vulkan  vulkan = p.program.create_vulkan_device();
    our_channel(p, vulkan)->accepts_nothing = true;
    p.session.set_quota(5);
    CHECK_EQ(p.status().partition, CULKAN_INACTIVE);
    CHECK_EQ(p.status().partition_reason, CULKAN_GPU_NOT_RESPONDING);

    const int before = sends(p);
    p.session.set_quota(4);
    p.program.render(vulkan);
    p.program.use_async_compute(vulkan);
    CHECK_EQ(sends(p), before);
    p.program.destroy(vulkan);
    CHECK_EQ(p.nvgpu.leftovers(), "");
}

TEST(a_gpu_that_hangs_holds_the_program_up_only_once) {
    Process      p({.quota = 3});
    const Vulkan vulkan = p.program.create_vulkan_device();
    p.nvgpu.set_busy(true);
    p.nvgpu.hangs = true;
    p.session.set_quota(5);
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 10; i++)
        p.program.call(vulkan.graphics.front(), kSetInterruption, SetInterruptionArgs{1, 1});
    p.program.remove_channel(vulkan.group, vulkan.graphics.front());
    CHECK(std::chrono::steady_clock::now() - start < 1500ms);
}

TEST(our_channel_is_quiet_while_the_driver_changes_the_context) {
    Process   p({.quota = 3});
    Vulkan    vulkan  = p.program.create_vulkan_device();
    const int channel = vulkan.graphics.front();

    // Our commands have to be finished before the driver starts. The stand-in checks that.
    const auto change = [&](uint32_t request, auto args) {
        const std::jthread gpu = keep_gpu_busy_for_a_moment(p);
        p.program.render(vulkan);
        p.program.call(channel, request, args);
    };
    change(kCreateObject, CreateObjectArgs{0xc797, 0, 0});
    change(kSetDepthCulling, SetDepthCullingArgs{});
    change(kSetInterruption, SetInterruptionArgs{1, 1});

    // And nothing new may come until it is done.
    p.nvgpu.slow = true;
    const std::jthread other([&] {
        for (unsigned i = 0; i < 500; i++) p.session.set_quota(1 + i % 6);
    });
    for (int i = 0; i < 100; i++) p.program.call(channel, kSetInterruption, SetInterruptionArgs{1, 1});
}

// ---- Closing ----

TEST(our_channel_closes_before_vulkan_takes_the_context_apart) {
    // The stand-in fails the test if it is still there when Vulkan removes its first channel.
    for (const bool commands_are_waiting : {false, true}) {
        Process p({.quota = 3});
        Vulkan  vulkan = p.program.create_vulkan_device();
        std::jthread gpu;
        if (commands_are_waiting) gpu = keep_gpu_busy_for_a_moment(p);
        p.program.render(vulkan);
        p.program.destroy(vulkan);
        CHECK_EQ(p.nvgpu.leftovers(), "");
        CHECK_EQ(p.status().partition, CULKAN_WAITING);

        CHECK(our_channel(p, p.program.create_vulkan_device())); // It opens again for the next one.
        CHECK_EQ(p.status().partition, CULKAN_ACTIVE);
    }
}

TEST(a_vulkan_device_can_be_destroyed_while_the_status_is_asked) {
    Process      p({.quota = 3});
    const Vulkan first  = p.program.create_vulkan_device();
    const Vulkan second = p.program.create_vulkan_device();

    // The status first tries to send what there was no room for. Then another thread comes.
    our_channel(p, first)->ring_is_full = true;
    p.session.set_quota(4);
    p.nvgpu.before[kSubmit] = [&] { p.program.destroy(second); };
    CHECK_EQ(p.status().partition, CULKAN_WAITING);
    CHECK(p.nvgpu.before.empty());
}

TEST(our_channel_is_removed_as_soon_as_the_driver_allows_it) {
    for (const int refusals : {1, 1000}) {
        Process      p({.quota = 3});
        const Vulkan vulkan = p.program.create_vulkan_device();
        p.nvgpu.refused[kRemoveChannel] = EAGAIN;
        if (refusals == 1) p.nvgpu.after[kRemoveChannel] = [&] { p.nvgpu.refused.clear(); };
        p.program.destroy(vulkan);
        CHECK_EQ(p.nvgpu.count_calls_of_culkan(kRemoveChannel), refusals == 1 ? 2 : 10);
        CHECK_EQ(p.nvgpu.leftovers(), ""); // In the end, closing its file removes it too.
    }
}

TEST(our_channel_closes_whatever_file_vulkan_closes_first) {
    Process p({.quota = 3});
    for (const size_t i : {0u, 1u, 2u, 3u}) {
        const Vulkan vulkan = p.program.create_vulkan_device();
        const auto   group  = p.nvgpu.group(vulkan.group);
        const int    first  = std::array{vulkan.group, vulkan.address_space, vulkan.graphics.back(),
                                     vulkan.async_compute.back()}[i];
        CHECK(p.nvgpu.channel_of_culkan(*group));
        p.program.close(first);
        CHECK(!p.nvgpu.channel_of_culkan(*group));
        for (const int file : vulkan.files())
            if (file != first) p.program.close(file);
        CHECK_EQ(p.nvgpu.leftovers(), "");
    }
}

TEST(our_channel_does_not_come_back_while_vulkan_takes_the_context_apart) {
    Process p({.quota = 3});
    Vulkan  vulkan = p.program.create_vulkan_device();
    p.program.remove_channel(vulkan.group, vulkan.graphics.front());
    const size_t calls = p.nvgpu.calls_of_culkan.size();
    p.session.set_quota(5);
    p.program.use_async_compute(vulkan);
    p.program.call(vulkan.async_compute.back(), kCreateObject, CreateObjectArgs{0xc7c0, 0, 0});
    CHECK_EQ(p.nvgpu.calls_of_culkan.size(), calls);
    CHECK(!our_channel(p, vulkan));
}

TEST(our_memory_leaves_vulkans_address_space_with_our_channel) {
    Process      p({.quota = 3});
    const Vulkan vulkan = p.program.create_vulkan_device();
    const auto   space  = p.nvgpu.address_space(vulkan.address_space);
    const size_t before = space->mapped.size();
    p.program.remove_channel(vulkan.group, vulkan.graphics.front());
    CHECK_EQ(space->mapped.size(), before - 1);
}

TEST(our_channel_is_not_removed_by_force) {
    // CUDA runs a very long kernel, and our commands wait for it. If the driver had to remove our
    // channel now, it could stop CUDA's channels too.
    Process      p({.quota = 3});
    const Vulkan vulkan = p.program.create_vulkan_device();
    p.program.create_cuda_context();
    p.nvgpu.set_busy(true);
    p.nvgpu.hangs = true;
    p.session.set_mode(CULKAN_INTRA_SM);
    p.program.remove_channel(vulkan.group, vulkan.graphics.front());
    CHECK(our_channel(p, vulkan));
    CHECK_EQ(p.nvgpu.count_calls_of_culkan(kRemoveChannel), 0);
    p.nvgpu.set_busy(false);
}

TEST(partitioning_starts_again_with_new_vulkan_devices) {
    Process p({.quota = 3});
    for (int i = 0; i < 100; i++) {
        Vulkan vulkan = p.program.create_vulkan_device();
        p.program.render(vulkan);
        CHECK_EQ(p.nvgpu.group(vulkan.group)->quota, beside_graphics(3));
        p.program.destroy(vulkan);
        CHECK_EQ(p.nvgpu.leftovers(), "");
    }
}

// ---- What the driver refuses ----

TEST(everything_else_works_if_the_channel_cannot_be_opened) {
    using Refusal = std::function<void(FakeNvgpu &)>;
    std::vector<Refusal> refusals;
    for (const uint32_t step :
         {kCreateChannel, kSetAddressSpace, kCreateSubcontext, kAddChannel, kSetWatchdog, kStartChannel,
          kCreateObject, kCreateMemory, kAllocateMemoryOnNode, kExportMemory, kMapOnGpu})
        refusals.emplace_back([step](FakeNvgpu &nvgpu) { nvgpu.refused[step] = EPERM; });
    for (const char *path : {kControlPath, kMemoryPath})
        refusals.emplace_back([path](FakeNvgpu &nvgpu) { nvgpu.missing_device = path; });
    refusals.emplace_back([](FakeNvgpu &nvgpu) { nvgpu.cannot_map = true; });

    for (const Refusal &refuse : refusals) {
        Process p({.quota = 3});
        refuse(p.nvgpu);
        Vulkan vulkan = p.program.create_vulkan_device();
        CHECK(!our_channel(p, vulkan));
        CHECK_EQ(p.nvgpu.group(vulkan.group)->subcontexts.size(), 4u); // only Vulkan's
        CHECK(p.nvgpu.count_calls_of_culkan(kRemoveChannel) <= 1);     // It gives up at once.
        CHECK_EQ(p.status().partition, CULKAN_INACTIVE);
        CHECK_EQ(p.status().partition_reason, CULKAN_DRIVER_REFUSED);

        // Culkan does not try it again and again. But with the next device, it may work.
        const size_t calls = p.nvgpu.calls_of_culkan.size();
        p.session.set_quota(4);
        p.program.render(vulkan);
        p.program.use_async_compute(vulkan);
        CHECK_EQ(p.nvgpu.calls_of_culkan.size(), calls);
        p.program.destroy(vulkan);
        CHECK_EQ(p.nvgpu.leftovers(), "");

        p.nvgpu.refused.clear();
        p.nvgpu.missing_device = "";
        p.nvgpu.cannot_map     = false;
        p.program.create_vulkan_device();
        CHECK_EQ(p.status().partition, CULKAN_ACTIVE);
    }
}

TEST(vulkans_group_is_only_touched_when_everything_else_is_ready) {
    for (const uint32_t step : {kCreateMemory, kAllocateMemoryOnNode, kExportMemory, kMapOnGpu,
                                kCreateChannel, kSetAddressSpace}) {
        Process p({.quota = 3});
        p.nvgpu.refused[step] = EPERM;
        const Vulkan vulkan   = p.program.create_vulkan_device();
        CHECK_EQ(p.nvgpu.count_calls_of_culkan(step), 1);
        for (const FakeNvgpu::Call &call : p.nvgpu.calls_of_culkan) CHECK(call.file != vulkan.group);
    }
}

TEST(sharing_works_if_the_channel_cannot_be_opened) {
    Process p({.quota = 3});
    p.nvgpu.refused[kStartChannel] = EPERM;
    p.program.create_vulkan_device();
    p.program.create_cuda_context();
    CHECK_EQ(p.status().sharing, CULKAN_ACTIVE);
    CHECK_EQ(p.status().channels, 8u);
}

TEST(the_log_says_once_that_the_channel_cannot_be_opened) {
    Process p({.quota = 3});
    p.nvgpu.refused[kStartChannel] = EPERM;
    const LogCapture log(LogLevel::Error);
    Vulkan           vulkan = p.program.create_vulkan_device();
    p.program.render(vulkan);
    CHECK_EQ(log.text(),
             "culkan: NVIDIA's driver refused to start a channel (Operation not permitted)\n"
             "culkan: Culkan has no channel in the graphics context " + std::to_string(vulkan.group) +
                 ", so the mode and the quota have no effect\n");
}

// ---- Threads ----

TEST(settings_from_several_threads_arrive_in_order) {
    Process    p({.quota = 3});
    Vulkan     vulkan = p.program.create_vulkan_device();
    const auto group  = p.nvgpu.group(vulkan.group);
    for (int round = 0; round < 20; round++) {
        {
            std::vector<std::jthread> threads;
            for (int i = 0; i < 3; i++)
                threads.emplace_back([&] {
                    for (unsigned n = 0; n < 100; n++) p.session.set_quota(1 + n % 6);
                });
            threads.emplace_back([&] {
                for (int n = 0; n < 100; n++) p.program.render(vulkan);
            });
        }
        CHECK_EQ(p.status().partition, CULKAN_ACTIVE);
        CHECK_EQ(group->quota, beside_graphics(p.status().quota));
    }
}

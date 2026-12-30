// How CUDA joins Vulkan's context, what can go wrong, and what happens at the end.
#include "drivers/nvgpu/calls.h"
#include "log_capture.h"
#include "process.h"
#include "test.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <csignal>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace culkan;
using namespace culkan::nvgpu;
using namespace test;
using Vulkan = FakeProgram::Vulkan;
using Cuda   = FakeProgram::Cuda;

namespace {

constexpr uint32_t kAtAnyInstruction = 4;
constexpr uint32_t kQuotaOfVulkan    = beside_graphics(FakeProgram::kQuotaOfVulkan);

// How often has Culkan given commands to the GPU?
int sends_of_culkan(Process &p) { return p.nvgpu.count_calls_of_culkan(kSubmit); }

// How many of CUDA's channels for kernels are really in this group?
size_t channels_in(const FakeNvgpu::Group &group, const Cuda &cuda, Process &p) {
    return static_cast<size_t>(std::ranges::count_if(
        cuda.channels, [&](int file) { return p.nvgpu.channel(file)->group.get() == &group; }));
}

// How many subcontexts and channels does a group have, without those of Culkan's own channel?
size_t subcontexts_in(const FakeNvgpu::Group &group, Process &p) {
    return group.subcontexts.size() - (p.nvgpu.channel_of_culkan(group) ? 1 : 0);
}
size_t channels_in(const FakeNvgpu::Group &group, Process &p) {
    return group.channels.size() - (p.nvgpu.channel_of_culkan(group) ? 1 : 0);
}

// What is mapped at this address, if anything?
FakeNvgpu::MemoryPointer memory_at(uint64_t address, int address_space, Process &p) {
    const auto &mapped = p.nvgpu.address_space(address_space)->mapped;
    const auto  found  = mapped.find(address);
    return found == mapped.end() ? nullptr : found->second;
}

} // namespace

// ---- Who joins ----

TEST(cuda_joins_and_its_copy_channels_stay_behind) {
    Process      p;
    const Vulkan vulkan = p.program.create_vulkan_device();
    const Cuda   cuda   = p.program.create_cuda_context();
    CHECK_EQ(channels_in(*p.nvgpu.group(vulkan.group), cuda, p), 8u);
    CHECK_EQ(p.nvgpu.group(cuda.group)->channels.size(), 0u);
    for (const int group : cuda.copy_groups) CHECK_EQ(p.nvgpu.group(group)->channels.size(), 4u);
    CHECK_EQ(p.status().sharing, CULKAN_ACTIVE);
    CHECK_EQ(p.status().channels, 8u);

    // Its channels are in a subcontext with its own address space.
    const auto channel = p.nvgpu.channel(cuda.channels.front());
    CHECK(channel->subcontext != kGraphicsSubcontext);
    CHECK(channel->address_space != p.nvgpu.channel(vulkan.graphics.front())->address_space);
}

TEST(a_vulkan_device_with_one_queue_is_enough) {
    Process      p;
    const Vulkan vulkan = p.program.create_vulkan_device(1);
    const Cuda   cuda   = p.program.create_cuda_context();
    CHECK_EQ(channels_in(*p.nvgpu.group(vulkan.group), cuda, p), 8u);
}

TEST(cuda_does_not_join_a_group_without_async_compute) {
    Process      p;
    const Vulkan vulkan = p.program.create_vulkan_device(0); // It only has the small groups so far.
    const Cuda   cuda   = p.program.create_cuda_context();
    CHECK_EQ(p.nvgpu.group(cuda.group)->channels.size(), 8u);
    CHECK_EQ(p.status().sharing, CULKAN_INACTIVE);
    CHECK_EQ(p.status().sharing_reason, CULKAN_CUDA_STARTED_FIRST);
}

TEST(cuda_stays_on_its_own_if_it_starts_before_vulkan) {
    Process    p;
    const Cuda first = p.program.create_cuda_context();
    CHECK_EQ(p.status().sharing, CULKAN_INACTIVE);
    CHECK_EQ(p.status().sharing_reason, CULKAN_CUDA_STARTED_FIRST);

    // As long as it exists, other CUDA contexts stay on their own too.
    const Vulkan vulkan = p.program.create_vulkan_device();
    const Cuda   second = p.program.create_cuda_context();
    CHECK_EQ(p.nvgpu.group(first.group)->channels.size(), 8u);
    CHECK_EQ(p.nvgpu.group(second.group)->channels.size(), 8u);

    p.program.destroy(first);
    p.program.destroy(second);
    CHECK_EQ(p.status().sharing, CULKAN_WAITING);
    const Cuda third = p.program.create_cuda_context();
    CHECK_EQ(channels_in(*p.nvgpu.group(vulkan.group), third, p), 8u);
    CHECK_EQ(p.status().sharing, CULKAN_ACTIVE);
}

TEST(every_cuda_context_gets_a_subcontext_of_its_own) {
    Process      p;
    const Vulkan vulkan = p.program.create_vulkan_device();
    const auto   group  = p.nvgpu.group(vulkan.group);
    const Cuda   first  = p.program.create_cuda_context();
    const Cuda   second = p.program.create_cuda_context();
    CHECK_EQ(channels_in(*group, first, p), 8u);
    CHECK_EQ(channels_in(*group, second, p), 8u);
    CHECK_EQ(p.status().channels, 16u);
    CHECK(p.nvgpu.channel(first.channels[0])->subcontext !=
          p.nvgpu.channel(second.channels[0])->subcontext);
}

TEST(a_channel_on_another_run_list_stays_behind) {
    // The driver would not accept it in Vulkan's group.
    Process p;
    p.program.create_vulkan_device();
    const Cuda copies  = p.program.start_cuda();
    const int  channel = p.program.create_channel(copies.control, copies.address_space, 3);
    p.program.call(copies.group, kAddChannel, AddChannelArgs{channel, 1, {}});
    CHECK(p.nvgpu.channel(channel)->group == p.nvgpu.group(copies.group));
    CHECK_EQ(p.nvgpu.count_calls_of_culkan(kAddChannel), 0);

    p.program.create_cuda_context(); // It does not keep the others from joining.
    CHECK_EQ(p.status().channels, 8u);
}

TEST(a_new_cuda_context_joins_after_the_old_one_is_gone) {
    Process      p;
    const Vulkan vulkan      = p.program.create_vulkan_device();
    const auto   group       = p.nvgpu.group(vulkan.group);
    const auto   subcontexts = group->subcontexts.size();
    for (int i = 0; i < 100; i++) { // More often than there are subcontexts.
        const Cuda cuda = p.program.create_cuda_context();
        CHECK_EQ(channels_in(*group, cuda, p), 8u);
        p.program.destroy(cuda);
        CHECK_EQ(p.status().sharing, CULKAN_WAITING);
        CHECK_EQ(subcontexts_in(*group, p), subcontexts);
    }
}

TEST(with_several_vulkan_devices_cuda_joins_the_one_with_the_most_channels) {
    Process      p;
    const Vulkan small  = p.program.create_vulkan_device(1);
    const Vulkan large  = p.program.create_vulkan_device(3);
    const Vulkan medium = p.program.create_vulkan_device(2);
    CHECK_EQ(p.status().sharing, CULKAN_WAITING); // None of their channels has been taken for CUDA's.
    const Cuda first = p.program.create_cuda_context();
    CHECK_EQ(channels_in(*p.nvgpu.group(large.group), first, p), 8u);

    // All CUDA contexts join the same one, so it does not matter to them if another one is destroyed.
    const Vulkan largest = p.program.create_vulkan_device(8);
    const Cuda   second  = p.program.create_cuda_context();
    CHECK_EQ(channels_in(*p.nvgpu.group(large.group), second, p), 8u);
    p.program.destroy(largest);
    p.program.destroy(small);
    CHECK_EQ(p.status().channels, 16u);
    CHECK_EQ(p.status().sharing, CULKAN_ACTIVE);

    // New CUDA contexts can join another one after that.
    p.program.destroy(large);
    CHECK_EQ(p.status().sharing_reason, CULKAN_GRAPHICS_CLOSED);
    p.program.destroy(first);
    p.program.destroy(second);
    const Cuda third = p.program.create_cuda_context();
    CHECK_EQ(channels_in(*p.nvgpu.group(medium.group), third, p), 8u);
}

TEST(async_compute_channels_of_another_graphics_driver_are_not_taken_for_cudas) {
    // This one never sets up depth culling, so it cannot be told from CUDA that way.
    Process      p;
    const Vulkan vulkan = p.program.create_vulkan_device();
    const Cuda   other  = p.program.start_cuda();
    for (const uint32_t subcontext : {0u, 1u}) {
        const int channel = p.program.create_channel(other.control, other.address_space, 0);
        p.program.call(other.group, kAddChannel, AddChannelArgs{channel, subcontext, {}});
    }
    CHECK_EQ(p.nvgpu.group(other.group)->channels.size(), 2u);
    CHECK_EQ(p.status().sharing, CULKAN_WAITING);
}

// ---- What the driver refuses ----

TEST(cuda_runs_on_its_own_if_the_driver_refuses_a_step) {
    for (const uint32_t step : {kCreateSubcontext, kAddChannel}) {
        Process      p;
        const Vulkan vulkan      = p.program.create_vulkan_device();
        const auto   group       = p.nvgpu.group(vulkan.group);
        const auto   subcontexts = group->subcontexts.size();
        p.nvgpu.refused[step]    = EINVAL;
        Cuda cuda                = p.program.create_cuda_context();
        CHECK_EQ(p.nvgpu.group(cuda.group)->channels.size(), 8u);
        CHECK_EQ(p.status().sharing, CULKAN_INACTIVE);
        CHECK_EQ(p.status().sharing_reason, CULKAN_DRIVER_REFUSED);
        CHECK_EQ(p.nvgpu.count_calls_of_culkan(step), 1); // It is not tried again.
        CHECK_EQ(group->subcontexts.size(), subcontexts);

        p.program.destroy(cuda);
        p.nvgpu.refused.clear();
        cuda = p.program.create_cuda_context();
        CHECK_EQ(channels_in(*group, cuda, p), 8u);
    }
}

TEST(cuda_goes_on_if_only_some_of_its_channels_could_join) {
    Process      p;
    const Vulkan vulkan = p.program.create_vulkan_device();
    Cuda         cuda   = p.program.start_cuda();
    for (int i = 0; i < 3; i++) p.program.add_cuda_channel(cuda);
    CHECK_EQ(p.status().channels, 3u);
    p.nvgpu.refused[kAddChannel] = EINVAL;
    for (int i = 3; i < 8; i++) p.program.add_cuda_channel(cuda);
    p.program.finish_cuda(cuda);

    CHECK_EQ(channels_in(*p.nvgpu.group(vulkan.group), cuda, p), 3u);
    CHECK_EQ(p.nvgpu.group(cuda.group)->channels.size(), 5u);
    CHECK_EQ(p.nvgpu.group(cuda.group)->cache_calls, 1); // It is not empty, so this call goes there.
    CHECK_EQ(p.status().sharing, CULKAN_INACTIVE);
    CHECK_EQ(p.status().sharing_reason, CULKAN_DRIVER_REFUSED);

    p.program.destroy(cuda);
    p.program.destroy(vulkan);
    CHECK_EQ(p.nvgpu.leftovers(), "");
}

TEST(the_log_says_once_that_cuda_cannot_share) {
    Process      p;
    const Vulkan vulkan          = p.program.create_vulkan_device();
    p.nvgpu.refused[kAddChannel] = EINVAL;
    const LogCapture log(LogLevel::Error);
    p.program.create_cuda_context();
    CHECK_EQ(log.text(),
             "culkan: NVIDIA's driver refused to put a channel into Vulkan's group (Invalid argument)\n"
             "culkan: CUDA cannot join the graphics context " +
                 std::to_string(vulkan.group) + ", so it runs on its own\n");
}

TEST(cuda_runs_on_its_own_if_there_are_no_more_subcontexts) {
    Process      p;
    const Vulkan vulkan = p.program.create_vulkan_device();
    for (size_t used = p.nvgpu.group(vulkan.group)->subcontexts.size(); used < 64; used++)
        p.program.call(vulkan.group, kCreateSubcontext,
                       CreateSubcontextArgs{kAsyncSubcontext, vulkan.address_space, 0, 0});
    const Cuda cuda = p.program.create_cuda_context();
    CHECK_EQ(p.nvgpu.group(cuda.group)->channels.size(), 8u);
    CHECK_EQ(p.status().sharing_reason, CULKAN_DRIVER_REFUSED);
}

TEST(the_subcontext_for_graphics_is_never_used_for_compute) {
    FakeNvgpu              nvgpu;
    const Calls            calls(nvgpu);
    const int              control = nvgpu.open_control_file();
    CreateAddressSpaceArgs address_space{};
    CreateGroupArgs        group{};
    CHECK_EQ(nvgpu.driver_call(control, kCreateAddressSpace, &address_space), 0);
    CHECK_EQ(nvgpu.driver_call(control, kCreateGroup, &group), 0);
    for (uint32_t i = 1; i < 64; i++)
        CHECK_EQ(calls.create_subcontext(group.file, address_space.file).value_or(0), i);

    // It is the only one that is left, so the driver gives it out.
    CHECK(!calls.create_subcontext(group.file, address_space.file));
    CHECK(!nvgpu.group(group.file)->subcontexts.contains(kGraphicsSubcontext));
}

// ---- Calls to a group that has become empty ----

TEST(cuda_can_ask_for_every_kind_of_interruption) {
    Process      p;
    const Vulkan vulkan = p.program.create_vulkan_device();
    const Cuda   cuda   = p.program.create_cuda_context();

    // The driver refuses this one beside graphics. CUDA does not get to know, but Vulkan does.
    SetInterruptionArgs args{0, kAtAnyInstruction};
    CHECK_EQ(p.program.try_call(cuda.channels.front(), kSetInterruption, &args), 0);
    CHECK_EQ(p.program.try_call(vulkan.graphics.front(), kSetInterruption, &args), EINVAL);
}

TEST(calls_about_the_cache_go_to_vulkans_group_if_cudas_is_empty) {
    Process      p;
    const Vulkan vulkan = p.program.create_vulkan_device();
    const auto   group  = p.nvgpu.group(vulkan.group);
    const Cuda   cuda   = p.program.create_cuda_context();
    CHECK_EQ(group->cache_calls, 1);

    CacheArgs args{4, 0};
    for (const uint32_t request : {kSetCacheWays, kGetCacheWays, kSetCachePromotion})
        CHECK_EQ(p.program.try_call(cuda.group, request, &args), 0);
    CHECK_EQ(group->cache_calls, 4);

    // A channel that CUDA has taken out does not come back to its own group.
    p.program.remove_channel(cuda.group, cuda.channels.front());
    CHECK_EQ(p.program.try_call(cuda.group, kSetCacheWays, &args), 0);
    CHECK_EQ(group->cache_calls, 5);

    // Later there is no other group that could do it. CUDA can live with that.
    p.program.destroy(vulkan);
    CHECK_EQ(p.program.try_call(cuda.group, kSetCacheWays, &args), 0);
    CHECK_EQ(group->cache_calls, 5);
}

// ---- The end ----

TEST(cuda_can_take_its_channels_out_of_the_group_again) {
    Process      p;
    const Vulkan vulkan      = p.program.create_vulkan_device();
    const auto   group       = p.nvgpu.group(vulkan.group);
    const auto   channels    = group->channels.size();
    const auto   subcontexts = group->subcontexts.size();
    for (int i = 0; i < 100; i++) {
        const Cuda cuda = p.program.create_cuda_context();
        for (const int channel : cuda.channels) {
            CHECK_EQ(subcontexts_in(*group, p), subcontexts + 1); // It stays until it is empty.
            p.program.remove_channel(cuda.group, channel);
        }
        CHECK_EQ(channels_in(*group, p), channels);
        CHECK_EQ(subcontexts_in(*group, p), subcontexts);
        p.program.destroy(cuda);
    }
}

TEST(a_subcontext_is_created_again_after_its_last_channel_is_gone) {
    for (const bool removes_channels : {false, true}) {
        Process      p;
        const Vulkan vulkan = p.program.create_vulkan_device();
        Cuda         cuda   = p.program.start_cuda();
        for (int i = 0; i < 3; i++) {
            const int channel = p.program.add_cuda_channel(cuda);
            CHECK(p.nvgpu.channel(channel)->group == p.nvgpu.group(vulkan.group));
            if (removes_channels) p.program.remove_channel(cuda.group, channel);
            p.program.close(channel);
        }
        const int of_our_channel = 1;
        CHECK_EQ(p.nvgpu.count_calls_of_culkan(kCreateSubcontext), 3 + of_our_channel);
    }
}

TEST(cuda_is_told_if_a_channel_cannot_be_removed_yet) {
    Process      p;
    const Vulkan vulkan = p.program.create_vulkan_device();
    const Cuda   cuda   = p.program.create_cuda_context();

    p.nvgpu.set_busy(true);
    p.program.submit_something(cuda.channels[0], cuda.address_space);
    RemoveChannelArgs channel = cuda.channels[0];
    CHECK_EQ(p.program.try_call(cuda.group, kRemoveChannel, &channel), EAGAIN);

    p.nvgpu.set_busy(false);
    CHECK_EQ(p.program.try_call(cuda.group, kRemoveChannel, &channel), 0);
    CHECK_EQ(p.program.try_call(cuda.group, kRemoveChannel, &channel), EINVAL); // as without Culkan
}

TEST(cuda_keeps_its_channels_when_vulkan_is_destroyed) {
    for (const bool removes_channels : {false, true}) {
        Process      p;
        const Vulkan vulkan = p.program.create_vulkan_device();
        const auto   group  = p.nvgpu.group(vulkan.group);
        Cuda         cuda   = p.program.create_cuda_context();
        p.program.destroy(vulkan);
        CHECK_EQ(channels_in(*group, cuda, p), 8u);
        CHECK_EQ(p.status().sharing, CULKAN_INACTIVE);
        CHECK_EQ(p.status().sharing_reason, CULKAN_GRAPHICS_CLOSED);

        // Neither a channel that comes later nor another CUDA context joins what is left of it.
        const int  late   = p.program.add_cuda_channel(cuda);
        const Cuda second = p.program.create_cuda_context();
        CHECK(p.nvgpu.channel(late)->group == p.nvgpu.group(cuda.group));
        CHECK_EQ(p.nvgpu.group(second.group)->channels.size(), 8u);

        if (removes_channels)
            for (const int channel : cuda.channels) p.program.remove_channel(cuda.group, channel);
        p.program.destroy(cuda);
        CHECK_EQ(group->channels.size(), 0u);
        CHECK_EQ(p.status().sharing_reason, CULKAN_GRAPHICS_CLOSED);
    }
}

TEST(depth_culling_data_is_only_saved_if_cuda_cannot_share) {
    for (const bool share : {false, true}) {
        Process      p({.share = share});
        const Vulkan vulkan = p.program.create_vulkan_device();
        CHECK_EQ(p.nvgpu.group(vulkan.group)->saves_depth_culling, !share);
    }
}

TEST(vulkan_can_be_destroyed_at_any_moment) {
    // Another thread does it around one of the calls that Culkan makes for CUDA, which must not notice.
    const std::pair<decltype(&FakeNvgpu::before), uint32_t> moments[] = {
        {&FakeNvgpu::before, kCreateSubcontext}, {&FakeNvgpu::before, kAddChannel},
        {&FakeNvgpu::after, kAddChannel},        {&FakeNvgpu::before, kSetCacheWays},
        {&FakeNvgpu::before, kRemoveChannel},    {&FakeNvgpu::after, kRemoveChannel},
        {&FakeNvgpu::before, kDeleteSubcontext},
    };
    for (const auto &[moment, request] : moments) {
        Process      p;
        const Vulkan vulkan        = p.program.create_vulkan_device();
        (p.nvgpu.*moment)[request] = [&] { p.program.destroy(vulkan); };
        Cuda cuda                  = p.program.start_cuda();
        p.program.add_cuda_channel(cuda);
        p.program.finish_cuda(cuda);
        p.program.remove_channel(cuda.group, cuda.channels.front());
        CHECK((p.nvgpu.*moment).empty());
        CHECK_EQ(p.status().sharing, CULKAN_INACTIVE);
        CHECK_EQ(p.status().sharing_reason, CULKAN_GRAPHICS_CLOSED);

        p.program.destroy(cuda);
        CHECK_EQ(p.status().sharing, CULKAN_WAITING);
        CHECK_EQ(p.nvgpu.leftovers(), "");
    }
}

TEST(sharing_starts_again_with_new_contexts) {
    Process p;
    for (int i = 0; i < 3; i++) {
        const Vulkan vulkan = p.program.create_vulkan_device();
        const Cuda   cuda   = p.program.create_cuda_context();
        CHECK_EQ(p.status().sharing, CULKAN_ACTIVE);
        CHECK_EQ(p.status().channels, 8u);
        p.program.destroy(vulkan);
        p.program.destroy(cuda);
        CHECK_EQ(p.status().sharing, CULKAN_WAITING);
        CHECK_EQ(p.nvgpu.leftovers(), "");
    }
}

TEST(files_can_be_closed_in_any_order) {
    std::mt19937 random(1);
    for (int i = 0; i < 300; i++) {
        // From 1000 on, some numbers have a flag in Objects::may_contain(), and others are too high.
        const int lowest = i % 3 ? 3 : 1000;
        Process   p(i % 2 ? Settings{.quota = 3} : Settings{},
                  [&](FakeNvgpu &nvgpu) { nvgpu.lowest_file = lowest; });

        std::vector<int> files = p.program.create_vulkan_device().files();
        for (int contexts = 0; contexts < 2; contexts++)
            for (const int file : p.program.create_cuda_context().files()) files.push_back(file);
        CHECK_EQ(p.status().channels, 16u);

        std::ranges::shuffle(files, random);
        for (const int file : files) p.program.close(file);
        CHECK_EQ(p.nvgpu.leftovers(), "");
        CHECK_EQ(p.status().sharing, CULKAN_WAITING);
        CHECK_EQ(p.status().channels, 0u);
    }
}

TEST(a_file_number_that_is_used_again_stands_for_something_new) {
    Process    p;
    const Cuda before = p.program.create_cuda_context(); // on its own, because there is no Vulkan yet
    p.program.destroy(before);

    // Vulkan's files now have the numbers that CUDA's had, and the other way round.
    const Vulkan vulkan = p.program.create_vulkan_device();
    CHECK_EQ(vulkan.control, before.control);
    CHECK_EQ(p.status().sharing, CULKAN_WAITING);
    const int control = vulkan.control;
    p.program.destroy(vulkan);
    const Cuda cuda = p.program.create_cuda_context();
    CHECK_EQ(cuda.control, control);
    CHECK_EQ(p.nvgpu.group(cuda.group)->channels.size(), 8u);
    CHECK_EQ(p.status().sharing_reason, CULKAN_CUDA_STARTED_FIRST);
}

TEST(files_that_were_closed_without_our_notice_do_no_harm) {
    Process      p({.quota = 3});
    const Vulkan old_vulkan = p.program.create_vulkan_device();
    const Cuda   old_cuda   = p.program.create_cuda_context();
    for (const auto &files : {old_vulkan.files(), old_cuda.files()})
        for (const int file : files)
            if (file != old_vulkan.control) p.nvgpu.close_file(file, /*culkan_knows=*/false);
    p.program.close(old_vulkan.control); // Nothing would tell a new control file from this one.

    // Their numbers stand for something else now, so Culkan must not use them for its own calls.
    const size_t calls = p.nvgpu.calls_of_culkan.size();
    const Cuda   cuda  = p.program.create_cuda_context();
    CHECK_EQ(p.nvgpu.group(cuda.group)->channels.size(), 8u);
    CHECK_EQ(p.nvgpu.calls_of_culkan.size(), calls);

    Vulkan vulkan = p.program.create_vulkan_device();
    p.program.render(vulkan);
    CHECK_EQ(p.nvgpu.group(vulkan.group)->quota, beside_graphics(3));
}

// ---- The macro engine and its switch buffer ----
//
// The GPU of these tests faults if the engine enters or leaves a subcontext that does not have the buffer. In all
// tests, CUDA uses the engine when it creates a context, and Vulkan uses it for async compute work.

TEST(cuda_has_the_same_switch_buffer_as_vulkan) {
    Process      p;
    Vulkan       vulkan = p.program.create_vulkan_device();
    const Cuda   cuda   = p.program.create_cuda_context();
    const auto   buffer = memory_at(vulkan.switch_buffer, cuda.address_space, p);
    CHECK(buffer && buffer == memory_at(vulkan.switch_buffer, vulkan.address_space, p));
    CHECK_EQ(p.nvgpu.count_calls_of_culkan(kMapOnGpu), 1); // for eight channels
    for (int i = 0; i < 3; i++) {
        p.program.use_async_compute(vulkan);
        p.program.submit_something(cuda.channels.front(), cuda.address_space);
    }
    CHECK_EQ(sends_of_culkan(p), 0); // Nobody has to look after the engine while CUDA is there.
}

TEST(the_macro_engine_leaves_a_subcontext_of_cuda_before_it_ends) {
    for (const bool removes_channels : {false, true}) {
        Process p;
        Vulkan  vulkan = p.program.create_vulkan_device();
        for (int i = 0; i < 3; i++) {
            const Cuda cuda = p.program.create_cuda_context();
            if (removes_channels)
                for (const int channel : cuda.channels) p.program.remove_channel(cuda.group, channel);
            p.program.destroy(cuda);
            CHECK_EQ(sends_of_culkan(p), i + 1);
            const auto *ours = p.nvgpu.channel_of_culkan(*p.nvgpu.group(vulkan.group));
            CHECK(ours && p.nvgpu.group(vulkan.group)->macro_engine_in == ours->subcontext);
            p.program.use_async_compute(vulkan);
        }
        CHECK_EQ(p.status().partition, CULKAN_OFF);
        CHECK_EQ(p.nvgpu.group(vulkan.group)->quota, kQuotaOfVulkan);
    }
}

TEST(the_macro_engine_drops_its_state_when_vulkan_leaves_a_context_to_cuda) {
    Process p;
    p.program.destroy(p.program.create_vulkan_device());
    CHECK_EQ(sends_of_culkan(p), 0);

    Vulkan     vulkan = p.program.create_vulkan_device();
    const Cuda first  = p.program.create_cuda_context();
    const Cuda second = p.program.create_cuda_context();
    p.program.use_async_compute(vulkan);
    p.program.destroy(vulkan);
    CHECK_EQ(sends_of_culkan(p), 1);
    p.program.clear_memory(first);
    p.program.clear_memory(second);
    p.program.destroy(second); // Now, the engine can stay where it is.
    p.program.clear_memory(first);
    p.program.destroy(first);
    CHECK_EQ(sends_of_culkan(p), 1);
    CHECK_EQ(p.nvgpu.leftovers(), "");
}

TEST(a_new_cuda_context_gets_the_buffer_of_a_new_vulkan_device) {
    Process p;
    Vulkan  first = p.program.create_vulkan_device();
    Cuda    cuda  = p.program.create_cuda_context();
    cuda          = p.program.replace_cuda_context(cuda); // The buffer is still there.
    p.program.use_async_compute(first);
    CHECK_EQ(p.nvgpu.count_calls_of_culkan(kReserveAddresses), 1);

    // The new buffer can have the same address as the old one, or another one.
    for (const uint64_t offset : {0, 0x10000}) {
        p.program.destroy(first);
        p.nvgpu.first_address += offset;
        first = p.program.create_vulkan_device();
        cuda  = p.program.replace_cuda_context(cuda);
        p.program.use_async_compute(first);
        CHECK(memory_at(first.switch_buffer, cuda.address_space, p) ==
              memory_at(first.switch_buffer, first.address_space, p));
        CHECK_EQ(p.nvgpu.address_space(cuda.address_space)->reserved.size(), 1u);
    }
}

TEST(cuda_can_share_with_a_program_that_has_no_queue_for_async_compute) {
    Process p;
    p.program.has_async_compute = false;
    Vulkan     vulkan = p.program.create_vulkan_device();
    const Cuda cuda   = p.program.create_cuda_context();
    CHECK_EQ(p.status().sharing, CULKAN_ACTIVE);
    CHECK(p.nvgpu.address_space(cuda.address_space)->mapped.empty()); // There was other memory of that size.
    p.program.render(vulkan);
    p.program.destroy(cuda);
    p.program.create_cuda_context();
    p.program.destroy(vulkan);
    CHECK_EQ(sends_of_culkan(p), 0);
}

TEST(only_the_memory_right_before_the_group_is_a_switch_buffer) {
    Process p;
    Vulkan  vulkan = p.program.create_vulkan_device();
    p.program.allocate_on_gpu(vulkan.address_space, 0x3000); // The program can use that much, too.
    const Vulkan second = p.program.create_vulkan_device(4);
    const Cuda   cuda   = p.program.create_cuda_context();
    CHECK_EQ(channels_in(*p.nvgpu.group(second.group), cuda, p), 8u);
    CHECK_EQ(p.nvgpu.address_space(cuda.address_space)->mapped.size(), 1u);
    CHECK(memory_at(second.switch_buffer, cuda.address_space, p));
}

TEST(memory_that_is_no_switch_buffer_is_not_kept) {
    for (const bool share : {false, true}) {
        Process           p({.share = share});
        const Vulkan      vulkan = p.program.create_vulkan_device();
        const Cuda        cuda   = p.program.create_cuda_context();
        const std::string before = p.nvgpu.leftovers(); // among other things, all files that are open
        p.program.allocate_on_gpu(vulkan.address_space, share ? 0x1000 : 0x3000);
        p.program.allocate_on_gpu(cuda.address_space, 0x3000);
        CHECK_EQ(p.nvgpu.leftovers(), before);
    }
}

TEST(cuda_runs_on_its_own_if_it_cannot_get_the_switch_buffer) {
    for (const uint32_t step : {kReserveAddresses, kMapOnGpu}) {
        Process      p;
        const Vulkan vulkan   = p.program.create_vulkan_device();
        p.nvgpu.refused[step] = ENOMEM;
        Cuda cuda             = p.program.create_cuda_context();
        CHECK_EQ(p.status().sharing, CULKAN_INACTIVE);
        CHECK_EQ(p.status().sharing_reason, CULKAN_DRIVER_REFUSED);
        CHECK_EQ(p.nvgpu.group(cuda.group)->channels.size(), 8u);
        CHECK_EQ(p.nvgpu.count_calls_of_culkan(step), 1); // It is not tried again.
        CHECK(p.nvgpu.address_space(cuda.address_space)->reserved.empty());

        p.nvgpu.refused.clear();
        cuda = p.program.replace_cuda_context(cuda);
        CHECK_EQ(p.status().sharing, CULKAN_ACTIVE);
        CHECK(memory_at(vulkan.switch_buffer, cuda.address_space, p));
    }
}

// ---- Calls that are none of our business ----

TEST(the_gpu_can_sleep_until_the_program_uses_it) {
    Process   p;
    const int file = p.nvgpu.allocate_memory({});
    p.program.try_call(file, 0x5413, nullptr); // a question about the terminal
    p.program.close(file);
    CHECK(!p.nvgpu.was_asked_about_gpu);
    p.program.open_control_file();
    CHECK(p.nvgpu.was_asked_about_gpu);
    CHECK_EQ(std::string(p.status().chip), "GA10B");
}

TEST(a_program_that_does_not_ask_about_the_gpu_does_not_use_it) {
    // Culkan is loaded into many such programs. They get no control socket and no messages.
    const LogCapture log(LogLevel::Info);
    Process                p({.quota = 3}, [](FakeNvgpu &nvgpu) { nvgpu.architecture = 0x999; });
    const int              file = p.nvgpu.allocate_memory({});
    AddChannelArgs         args{};
    CHECK_EQ(p.program.try_call(file, kAddChannel, &args), ENOTTY);
    p.program.close(file);
    CHECK(!p.session.uses_gpu());
    CHECK_EQ(log.text(), "");

    p.program.open_control_file();
    p.program.open_control_file();
    CHECK(p.session.uses_gpu());
    CHECK_EQ(log.text(), "culkan: the GPU at igpu0 is not supported, so Culkan leaves it alone\n");
}

TEST(calls_of_others_pass_through) {
    Process      p;
    const Vulkan vulkan = p.program.create_vulkan_device();
    const Cuda   cuda   = p.program.create_cuda_context();
    const auto   group  = p.nvgpu.group(vulkan.group);
    const auto   before = group->channels.size();

    // A timer of the sound system has a call with the same number as the one that removes a channel.
    const int         timer   = p.nvgpu.allocate_memory({});
    RemoveChannelArgs channel = cuda.channels.front();
    CHECK_EQ(p.program.try_call(timer, kRemoveChannel, &channel), ENOTTY);
    CHECK_EQ(group->channels.size(), before);

    AddChannelArgs add{cuda.channels.front(), 1, {}};
    CHECK_EQ(p.program.try_call(12345, kAddChannel, &add), EBADF);
    CHECK_EQ(p.program.try_call(12345, 0xffffffff, &add), EBADF);

    // Programs also close files that do not exist.
    for (int file = -1; file < 50; file++) p.driver.on_close(file);
    p.driver.on_close(INT_MIN);
    CHECK_EQ(p.status().channels, 8u);
}

TEST(only_the_lower_half_of_a_request_counts) {
    // The kernel ignores the rest. Some programs fill it with copies of the sign.
    Process p;
    p.program.create_vulkan_device();
    const Cuda     cuda = p.program.start_cuda();
    AddChannelArgs args{p.program.create_channel(cuda.control, cuda.address_space, 0), 1, {}};
    CHECK_EQ(p.driver.on_call({Caller::Other, cuda.group, ~0ul << 32 | kAddChannel, &args}), 0);
    CHECK_EQ(p.status().channels, 1u);
}

TEST(an_address_space_that_we_have_not_seen_is_left_alone) {
    // The program may have got it from another process.
    Process                p({.quota = 3});
    const Vulkan           vulkan = p.program.create_vulkan_device();
    const Cuda             cuda   = p.program.start_cuda();
    CreateAddressSpaceArgs unseen{};
    CHECK_EQ(p.nvgpu.driver_call(cuda.control, kCreateAddressSpace, &unseen), 0);

    for (const int control : {vulkan.control, cuda.control}) {
        const int  file       = p.program.call(control, kCreateGroup, CreateGroupArgs{}).file;
        const auto subcontext = p.program.call(
            file, kCreateSubcontext, CreateSubcontextArgs{kAsyncSubcontext, unseen.file, 0, 0});
        const int channel = p.program.create_channel(control, unseen.file, 0);
        p.program.call(file, kAddChannel, AddChannelArgs{channel, subcontext.subcontext, {}});
        p.program.call(channel, kCreateObject, CreateObjectArgs{0xc7c0, 0, 0});
        CHECK_EQ(p.nvgpu.group(file)->channels.size(), 1u); // the program's
    }
    CHECK_EQ(p.status().sharing, CULKAN_WAITING);
}

TEST(calls_without_arguments_do_no_harm) {
    Process      p;
    const Vulkan vulkan  = p.program.create_vulkan_device();
    const Cuda   cuda    = p.program.create_cuda_context();
    const auto   refuses = [&](int file, std::initializer_list<uint32_t> requests) {
        for (const uint32_t request : requests)
            CHECK_EQ(p.program.try_call(file, request, nullptr), EFAULT);
    };
    refuses(vulkan.control, {kCreateAddressSpace, kCreateGroup, kCreateChannel});
    refuses(vulkan.address_space, {kSetAddressSpace, kMapOnGpu});
    refuses(vulkan.group, {kAddChannel, kRemoveChannel, kSetCacheWays});
    refuses(vulkan.async_compute.front(), {kSubmit, kCreateObject, kSetDepthCulling, kSetInterruption});
    refuses(cuda.group, {kAddChannel, kRemoveChannel});
    refuses(cuda.channels.front(), {kSubmit, kCreateObject});
    CHECK_EQ(p.status().channels, 8u);
}

// ---- Threads ----

TEST(a_signal_handler_can_close_other_files) {
    // If it has interrupted the thread that holds the driver's lock, it would wait for that forever.
    static Driver *driver;
    static int     file;
    Process        p;
    const Cuda     cuda = p.program.create_cuda_context();
    p.program.destroy(cuda);
    driver              = &p.driver;
    file                = cuda.group; // Its number is free again.
    const auto previous = std::signal(SIGUSR1, [](int) { driver->on_close(file); });

    std::atomic<bool> enough = false;
    std::atomic<int>  rounds = 0;
    std::thread       thread([&] {
        for (; !enough; rounds++) p.driver.on_close(100000); // Such a high number needs the lock.
    });
    for (int i = 0; i < 1000; i++) {
        for (const int before = rounds; rounds == before;) std::this_thread::yield();
        pthread_kill(thread.native_handle(), SIGUSR1);
    }
    enough = true;
    thread.join();
    std::signal(SIGUSR1, previous);
}

TEST(several_threads_can_use_cuda_and_vulkan_at_once) {
    Process p({.quota = 3});
    p.nvgpu.slow = true;
    std::vector<std::thread> threads;
    for (int i = 0; i < 2; i++) {
        threads.emplace_back([&p] {
            FakeProgram program(p.driver, p.nvgpu);
            for (int round = 0; round < 15; round++) {
                Vulkan vulkan = program.create_vulkan_device();
                program.render(vulkan);
                program.use_async_compute(vulkan);
                program.destroy(vulkan);
            }
        });
        threads.emplace_back([&p] {
            FakeProgram program(p.driver, p.nvgpu);
            for (int round = 0; round < 25; round++) {
                const Cuda cuda = program.create_cuda_context();
                program.destroy(cuda);
            }
        });
    }
    threads.emplace_back([&p] {
        for (unsigned round = 0; round < 1000; round++) {
            p.session.set_quota(round % 7);
            if (round % 100 == 0) p.session.set_mode(round % 200 ? CULKAN_INTRA_SM : CULKAN_INTER_SM);
            p.status();
        }
    });
    for (std::thread &thread : threads) thread.join();
    CHECK_EQ(p.nvgpu.leftovers(), "");
    CHECK_EQ(p.status().sharing, CULKAN_WAITING);
}

TEST(channels_that_join_at_the_same_time_get_the_same_subcontext) {
    Process      p;
    const Vulkan vulkan               = p.program.create_vulkan_device();
    const auto   group                = p.nvgpu.group(vulkan.group);
    const auto   subcontexts          = group->subcontexts.size();
    Cuda         cuda                 = p.program.start_cuda();
    p.nvgpu.before[kCreateSubcontext] = [&] { p.program.add_cuda_channel(cuda); }; // another thread
    p.program.add_cuda_channel(cuda);
    CHECK_EQ(p.status().channels, 2u);
    CHECK_EQ(p.nvgpu.count_calls_of_culkan(kCreateSubcontext), 2);
    CHECK_EQ(group->subcontexts.size(), subcontexts + 1);
}

TEST(channels_of_one_cuda_context_can_join_from_several_threads) {
    for (int round = 0; round < 20; round++) {
        Process      p;
        const Vulkan vulkan      = p.program.create_vulkan_device();
        const auto   group       = p.nvgpu.group(vulkan.group);
        const auto   subcontexts = group->subcontexts.size();
        Cuda         parts[4];
        parts[0] = p.program.start_cuda();
        for (int i = 1; i < 4; i++) parts[i] = parts[0];
        std::vector<std::thread> threads;
        for (Cuda &part : parts)
            threads.emplace_back([&] {
                for (int i = 0; i < 2; i++) FakeProgram(p.driver, p.nvgpu).add_cuda_channel(part);
            });
        for (std::thread &thread : threads) thread.join();
        CHECK_EQ(p.status().channels, 8u);
        CHECK_EQ(group->subcontexts.size(), subcontexts + 1);
    }
}

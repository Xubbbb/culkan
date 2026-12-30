// Plays the calls of a real program through the backend. The numbers of the files are those from the
// Jetson AGX Orin on which it ran.
#include "log_capture.h"
#include "process.h"
#include "test.h"

#include <cerrno>
#include <cstring>
#include <functional>
#include <string>

using namespace culkan;
using namespace culkan::nvgpu;
using namespace test;

namespace {

// Most numbers are the same after everything was created again.
constexpr int kVulkansControlFile  = 4;
constexpr int kVulkansAddressSpace = 7;
constexpr int kVulkansGroup        = 21; // the one in which it renders
constexpr int kLastAsyncCompute    = 29; // the last of its channels that is created
constexpr int kCudasControlFile    = 30;
constexpr int kCudasAddressSpace   = 32;
constexpr int kCudasGroup          = 34;
constexpr int kCudasChannels[]     = {35, 36, 37, 38, 39, 40, 41, 42};
constexpr int kCudasCopyGroups[]   = {43, 49};

// Where the driver has its two switch buffers. This is what it tells the GPU, which is not in the recording.
constexpr uint64_t kSwitchBuffers[] = {0x1ffc7d0000, 0x1ffd4b0000};

struct Playback : Process {
    explicit Playback(Settings settings, const std::function<void(FakeNvgpu &)> &prepare = {})
        : Process(settings, prepare) {
        // Vulkan's subcontexts have the numbers 1 to 3 in the recording. If our own channel opens before
        // they exist, it would really get one of these, but here it has to take another one.
        nvgpu.first_subcontext_of_culkan = 32;
    }

    // Plays everything up to and including the next call with this request to this file.
    void play_to(int file, uint32_t request) {
        play_while([&](const RecordedEvent &event) {
            return !(event.kind == RecordedEvent::Kind::Call && event.file == file &&
                     event.request == request);
        });
        play_one();
    }

    void play_until_cuda_starts() {
        play_while([](const RecordedEvent &event) { return event.file != kCudasControlFile; });
    }

    void play_the_rest() {
        play_while([](const RecordedEvent &) { return true; });
    }

private:
    template <typename Condition> void play_while(Condition condition) {
        while (next_ < events_.size() && condition(events_[next_])) play_one();
    }
    void play_one() { nvgpu.play_events(driver, {events_.at(next_++)}); }

    const std::vector<RecordedEvent> events_ = load_recording("orin-540.4.0-restart.txt");
    size_t                           next_   = 0;
};

template <typename Args> Args arguments_of(const FakeNvgpu::Call &call) {
    Args args;
    CHECK_EQ(call.arguments.size(), sizeof args);
    std::memcpy(&args, call.arguments.data(), sizeof args);
    return args;
}

} // namespace

TEST(cuda_joins_both_times) {
    Playback p({.share = true});
    for (const uint64_t switch_buffer : kSwitchBuffers) {
        p.play_to(kCudasGroup, kCreateSubcontext);
        p.nvgpu.calls_of_culkan.clear();
        p.play_to(kCudasGroup, kSetCacheWays);

        // With exactly these calls, CUDA and Vulkan have worked on a real Orin.
        auto next = [&, i = size_t{0}](int file, uint32_t request) mutable -> const FakeNvgpu::Call & {
            const FakeNvgpu::Call &call = p.nvgpu.calls_of_culkan.at(i++);
            CHECK_EQ(call.file, file);
            CHECK_EQ(call.request, request);
            CHECK_EQ(call.result, 0);
            return call;
        };
        if (switch_buffer != kSwitchBuffers[0]) { // CUDA still has the old one in its address space.
            const auto old = arguments_of<ReleaseAddressesArgs>(next(kCudasAddressSpace, kReleaseAddresses));
            CHECK_EQ(old.address, kSwitchBuffers[0]);
        }
        const auto space = arguments_of<ReserveAddressesArgs>(next(kCudasAddressSpace, kReserveAddresses));
        CHECK_EQ(space.address, switch_buffer);
        CHECK_EQ(space.pages, 3u);
        const auto buffer = arguments_of<MapOnGpuArgs>(next(kCudasAddressSpace, kMapOnGpu));
        CHECK_EQ(buffer.address, switch_buffer);
        const auto created = arguments_of<CreateSubcontextArgs>(next(kVulkansGroup, kCreateSubcontext));
        CHECK_EQ(created.address_space, kCudasAddressSpace);
        for (const int channel : kCudasChannels) {
            const auto added = arguments_of<AddChannelArgs>(next(kVulkansGroup, kAddChannel));
            CHECK_EQ(added.channel, channel);
            CHECK_EQ(added.subcontext, created.subcontext);
        }
        next(kVulkansGroup, kSetCacheWays); // CUDA has made this one for its own group.
        CHECK_EQ(p.nvgpu.calls_of_culkan.size(), switch_buffer == kSwitchBuffers[0] ? 12u : 13u);
        for (const int group : kCudasCopyGroups) CHECK_EQ(p.nvgpu.group(group)->channels.size(), 4u);

        const auto &of_vulkan = p.nvgpu.address_space(kVulkansAddressSpace)->mapped;
        const auto &of_cuda   = p.nvgpu.address_space(kCudasAddressSpace)->mapped;
        CHECK(of_cuda.at(switch_buffer) == of_vulkan.at(switch_buffer));
    }
}

TEST(everything_else_is_as_it_was) {
    Playback p({.share = true});
    p.play_the_rest();
    for (const RecordedPlatform::Change &change : p.nvgpu.changes)
        CHECK_EQ(change.call->request, kSetDepthCulling);
    for (const RecordedEvent *event : p.nvgpu.answered)
        CHECK(event->file == kCudasGroup || event->request == kSetInterruption);
    const size_t joined = 2 * 8, removed = 8, others = 2 * 2; // CUDA removes nothing from its second context.
    CHECK_EQ(p.nvgpu.answered.size(), joined + removed + others);
}

TEST(the_status_says_how_far_sharing_is) {
    Playback p({.share = true});
    CHECK(!p.session.uses_gpu());
    p.play_to(kVulkansControlFile, kDescribeGpu);
    const auto at_the_start = p.status();
    CHECK_EQ(std::string(at_the_start.chip), "GA10B");
    CHECK_EQ(std::string(at_the_start.address), "igpu0");
    CHECK_EQ(at_the_start.tpcs, 8u);
    CHECK_EQ(at_the_start.gpcs, 2u);
    CHECK_EQ(at_the_start.sharing, CULKAN_WAITING);
    CHECK_EQ(at_the_start.partition, CULKAN_OFF);

    p.play_until_cuda_starts();
    CHECK_EQ(p.status().sharing, CULKAN_WAITING);

    p.play_to(kCudasGroup, kAddChannel);
    CHECK_EQ(p.status().sharing, CULKAN_ACTIVE);
    CHECK_EQ(p.status().channels, 1u);

    p.play_to(kCudasGroup, kSetCacheWays);
    CHECK_EQ(p.status().sharing, CULKAN_ACTIVE);
    CHECK_EQ(p.status().sharing_reason, CULKAN_NO_REASON);
    CHECK_EQ(p.status().channels, 8u);

    p.play_to(kVulkansGroup, kRemoveChannel); // CUDA has destroyed its context before that.
    CHECK_EQ(p.status().sharing, CULKAN_WAITING);
    p.play_to(kCudasGroup, kSetCacheWays);
    CHECK_EQ(p.status().sharing, CULKAN_ACTIVE);
    CHECK_EQ(p.status().channels, 8u);

    p.play_to(kVulkansGroup, kRemoveChannel); // This time, CUDA is still there.
    CHECK_EQ(p.status().sharing, CULKAN_INACTIVE);
    CHECK_EQ(p.status().sharing_reason, CULKAN_GRAPHICS_CLOSED);
    p.play_the_rest();
    CHECK_EQ(p.status().sharing, CULKAN_INACTIVE);
}

TEST(nothing_changes_if_everything_is_off) {
    Playback p({.share = false});
    p.play_the_rest();
    CHECK_EQ(p.nvgpu.calls_of_culkan.size(), 0u);
    CHECK_EQ(p.nvgpu.changes.size(), 0u);
    CHECK_EQ(p.nvgpu.answered.size(), 0u);
    CHECK_EQ(p.nvgpu.environment.size(), 0u);
    CHECK_EQ(p.status().sharing, CULKAN_OFF);
}

TEST(nothing_changes_on_a_gpu_that_is_unknown) {
    const std::function<void(FakeNvgpu &)> reasons[] = {
        [](FakeNvgpu &nvgpu) { nvgpu.architecture = 0x999; },
        [](FakeNvgpu &nvgpu) { nvgpu.refused[kDescribeGpu] = EPERM; },
        [](FakeNvgpu &nvgpu) { nvgpu.refused[kListTpcs] = EPERM; },
    };
    for (const auto &reason : reasons) {
        Playback p({.share = true, .quota = 3}, reason);
        p.play_the_rest();
        p.session.set_quota(2);
        CHECK_EQ(p.nvgpu.calls_of_culkan.size(), 0u);
        CHECK_EQ(p.nvgpu.changes.size(), 0u);
        CHECK_EQ(p.nvgpu.answered.size(), 0u);
        CHECK_EQ(p.status().sharing, CULKAN_INACTIVE);
        CHECK_EQ(p.status().sharing_reason, CULKAN_UNKNOWN_GPU);
        CHECK_EQ(p.status().partition_reason, CULKAN_UNKNOWN_GPU);
    }
}

TEST(the_quota_is_there_when_the_program_starts_to_render) {
    Playback p({.share = false, .quota = 3});
    CHECK_EQ(p.nvgpu.environment["__GL_B9397F2F"], "0");
    CHECK_EQ(p.status().partition, CULKAN_WAITING);

    // Our channel opens when the first async compute channel is complete, and not before that.
    p.play_to(kVulkansGroup, kAddChannel);
    CHECK(!p.nvgpu.channel_of_culkan(*p.nvgpu.group(kVulkansGroup)));
    p.play_until_cuda_starts();
    const auto  group = p.nvgpu.group(kVulkansGroup);
    const auto *ours  = p.nvgpu.channel_of_culkan(*group);
    CHECK(ours);
    CHECK(!ours->watchdog);
    CHECK(ours->address_space == p.nvgpu.channel(kLastAsyncCompute)->address_space);
    CHECK_EQ(group->quota, beside_graphics(3));
    CHECK_EQ(group->mode, kInterSm);
    CHECK_EQ(p.status().partition, CULKAN_ACTIVE);
    CHECK(p.nvgpu.count_calls_of_culkan(kSubmit) > 10); // The driver resets it while it creates queues.

    // It closes again before Vulkan takes the context apart.
    p.play_to(kVulkansGroup, kRemoveChannel);
    CHECK(!p.nvgpu.channel_of_culkan(*group));
    CHECK_EQ(p.status().partition, CULKAN_WAITING);
    p.play_the_rest();
}

TEST(partitioning_can_be_switched_on_while_a_real_program_runs) {
    Playback p({.share = true});
    p.play_until_cuda_starts();
    CHECK_EQ(p.nvgpu.calls_of_culkan.size(), 0u);

    CHECK_EQ(p.session.set_quota(5), 5);
    const auto group = p.nvgpu.group(kVulkansGroup);
    CHECK_EQ(group->quota, beside_graphics(5));
    CHECK_EQ(group->mode, kInterSm);
    CHECK_EQ(p.status().partition, CULKAN_ACTIVE);

    // The setting is repeated for each of CUDA's channels, but the mode is not.
    const int before = p.nvgpu.count_calls_of_culkan(kSubmit);
    p.play_to(kCudasGroup, kSetCacheWays);
    CHECK_EQ(p.nvgpu.count_calls_of_culkan(kSubmit), before + 8);
    CHECK_EQ(group->mode_changes, 1);
    CHECK_EQ(p.status().channels, 8u);
    p.play_the_rest();
}

TEST(a_normal_run_prints_nothing_unless_it_is_asked_to) {
    for (const LogLevel level : {LogLevel::Error, LogLevel::Info}) {
        const LogCapture log(level);
        Playback               p({.share = true, .quota = 3});
        p.play_the_rest();
        CHECK_EQ(log.contains("CUDA's context 34 joins the graphics context 21"),
                 level == LogLevel::Info);
        CHECK_EQ(log.text().empty(), level == LogLevel::Error);
    }
}

TEST(partitioning_leaves_nothing_behind) {
    std::string left[2];
    for (const bool partition : {false, true}) {
        Playback p({.share = true, .quota = partition ? std::optional(3u) : std::nullopt});
        p.play_the_rest();
        left[partition] = p.nvgpu.leftovers();
    }
    CHECK_EQ(left[1], left[0]);
    CHECK(left[0] != ""); // The program has not closed what belongs to CUDA.
}

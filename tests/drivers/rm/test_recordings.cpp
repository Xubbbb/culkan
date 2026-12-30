// Plays the driver calls of real programs through the backend. In the first recording, a program
// starts Vulkan and then CUDA. In the others, it starts each of them a second time.
#include "drivers/rm/driver.h"
#include "fake_programs.h"
#include "log_capture.h"
#include "test.h"

#include <algorithm>
#include <cstring>
#include <deque>
#include <optional>
#include <sys/ioctl.h>
#include <thread>

using namespace culkan;
using namespace culkan::rm;
using namespace test;

namespace {

struct Program {
    const char          *recording;
    Handle               client, group;   // of Vulkan's graphics context. CUDA joins it.
    int                  compute_objects; // that Vulkan's driver creates for each device
    std::vector<FakeGpu> gpus = {FakeGpu{}};
};

// The program ran in a container. It could only use the second GPU of the computer there.
const FakeGpu kOtherGpu;
const FakeGpu kA800 = {
    .architecture = 0x170, .implementation = 0x0, .tpcs = {7, 7, 8, 8, 8, 8, 8}, .bus = 0x37, .minor = 1, .uuid = {1}};

const Program kVulkanThenCuda = {"rtx4090-610.43.02-vulkan-then-cuda.txt", 0xc1d0cf4c, 0xcef80003, 7};
const Program kRestart        = {"rtx4090-610.43.02-restart.txt", 0xc1d0cf56, 0xcef80003, 7};
const Program kRestartOnA800  = {
    "a800-610.57.04-restart.txt", 0xc1d00d76, 0xcee80003, 5, {kOtherGpu, kA800}};

const std::vector<Program> kAll      = {kVulkanThenCuda, kRestart, kRestartOnA800};
const std::vector<Program> kRestarts = {kRestart, kRestartOnA800};

// The arguments of a recorded call to RM, if it is this one, as the driver has left them.
template <typename Args> const Args *arguments_of(const RecordedEvent &event) {
    const bool is_it = event.kind == RecordedEvent::Kind::Call && _IOC_TYPE(event.request) == 'F' &&
                       _IOC_NR(event.request) == Args::kNumber && !event.memory.empty();
    return is_it ? reinterpret_cast<const Args *>(event.memory[0].after.data()) : nullptr;
}

// ---- Moments in the recordings ----

bool vulkan_creates_a_group(const RecordedEvent &event) {
    const auto *args = arguments_of<CreateArgs>(event);
    return args && event.caller == Caller::Graphics && args->type == kChannelGroup;
}
bool vulkan_creates_a_compute_object(const RecordedEvent &event) {
    const auto *args = arguments_of<CreateArgs>(event);
    return args && event.caller == Caller::Graphics && is_compute(args->type);
}
// The first group that Vulkan frees when it closes a device. It has freed channels of the graphics
// context before that.
bool vulkan_frees_a_group(const RecordedEvent &event) {
    const auto *args = arguments_of<FreeArgs>(event);
    return args && event.caller == Caller::Graphics &&
           (args->object >> 16 == kRestart.group >> 16 || args->object >> 16 == kRestartOnA800.group >> 16);
}
// The last step when CUDA creates a context, and the last one when it destroys the context.
bool cuda_selects_an_interruption(const RecordedEvent &event) {
    const auto *args = arguments_of<ControlArgs>(event);
    return args && event.caller == Caller::Cuda && args->command == kSetInterruption;
}
bool cuda_gives_up_its_address_space(const RecordedEvent &event) {
    return event.kind == RecordedEvent::Kind::Call && event.caller == Caller::Cuda &&
           event.request == UnregisterAddressSpaceArgs::kRequest;
}

bool something_is_freed(const RecordedEvent &event) { return arguments_of<FreeArgs>(event); }

// Vulkan's driver creates two groups for itself when it starts, before those for the first device.
constexpr int kOwnGroups = 2;

// ---- Playing ----

class Replay {
public:
    enum class Gpu { RunsAfterEachCall, WorksByItself };

    Replay(Process &process, const Program &program, Gpu gpu = Gpu::RunsAfterEachCall)
        : process_(process), gpu_(gpu) {
        process.kernel.gpus = program.gpus;
        for (RecordedEvent &event : load_recording(program.recording)) events_.push_back({std::move(event)});
    }

    // Plays everything up to the nth event from here for which this is true, with that event.
    void until(bool (*is_it)(const RecordedEvent &), int nth = 1) {
        while (nth > 0 && next_ < events_.size()) {
            nth -= is_it(events_[next_].front());
            play_next();
        }
        CHECK_EQ(nth, 0);
    }

    void to_the_end() {
        while (next_ < events_.size()) play_next();
        // The recordings end before the programs do.
        for (const auto &event : events_) {
            const int file = event.front().file;
            if (process_.kernel.path_of(file).empty()) continue;
            const FakeKernel::WorkingGpu working_gpu(process_.kernel);
            process_.session.driver()->on_close(file);
            process_.kernel.close_for_program(file);
        }
    }

private:
    void play_next() {
        // Culkan waits for the GPU when a CUDA context or a Vulkan device ends.
        std::optional<FakeKernel::WorkingGpu> working_gpu;
        if (something_is_freed(events_[next_].front())) working_gpu.emplace(process_.kernel);

        process_.kernel.play(*process_.session.driver(), events_[next_++]);
        if (gpu_ == Gpu::RunsAfterEachCall) process_.kernel.run_gpu();
    }

    Process                               &process_;
    const Gpu                              gpu_;
    std::deque<std::vector<RecordedEvent>> events_;
    size_t                                 next_ = 0;
};

// ---- What the backend has changed ----

// A word that reached the kernel driver with another value than recorded.
struct Difference {
    int      pointer_at; // -1 if it is in the arguments, or where they point to it
    size_t   offset;
    uint32_t before;
    uint32_t after;
};

std::vector<Difference> differences(const RecordedPlatform::Change &change) {
    const auto             &memory = change.call->memory;
    std::vector<Difference> result;
    for (size_t i = 0; i < memory.size(); i++) {
        for (size_t offset = 0; offset + 4 <= memory[i].before.size(); offset += 4) {
            // The pointers in the arguments are always different.
            const bool is_pointer = i == 0 && std::any_of(memory.begin(), memory.end(), [&](auto &m) {
                const auto at = static_cast<size_t>(m.pointer_at);
                return m.pointer_at >= 0 && offset >= at && offset < at + sizeof(void *);
            });
            Difference word{memory[i].pointer_at, offset, 0, 0};
            std::memcpy(&word.before, &memory[i].before[offset], 4);
            std::memcpy(&word.after, &change.sent[i][offset], 4);
            if (!is_pointer && word.before != word.after) result.push_back(word);
        }
    }
    return result;
}

struct Changes {
    int depth_culling = 0;
    int subcontexts   = 0;
    int channels      = 0;
};

// Counts the changed calls, and checks that nothing else about them has changed.
Changes count_changes(const FakeKernel &kernel) {
    Changes count;
    for (const RecordedPlatform::Change &change : kernel.changes) {
        const std::vector<Difference> words = differences(change);
        if (const auto *command = arguments_of<ControlArgs>(*change.call)) {
            CHECK_EQ(command->command, kSetDepthCulling);
            CHECK_EQ(words.size(), 1u);
            CHECK_EQ(words[0].offset, offsetof(DepthCullingParameters, mode));
            CHECK_EQ(words[0].before, kSaveDepthCulling);
            CHECK_EQ(words[0].after, kDropDepthCulling);
            count.depth_culling++;
            continue;
        }
        const auto *created = arguments_of<CreateArgs>(*change.call);
        if (!created) {
            fail();
            continue;
        }
        CHECK_EQ(words[0].pointer_at, -1);
        CHECK_EQ(words[0].offset, offsetof(CreateArgs, parent));
        if (created->type == kSubcontext) {
            CHECK_EQ(words.size(), 1u);
            count.subcontexts++;
        } else {
            CHECK(is_channel(created->type));
            CHECK_EQ(words.size(), 2u);
            CHECK_EQ(words[1].offset, offsetof(ChannelParametersStart, flags));
            CHECK_EQ(words[1].after, words[1].before | 0x10000050);
            count.channels++;
        }
    }
    return count;
}

// ---- The graphics context ----

FakeContext context_of(Process &process, const Program &program) {
    return process.kernel.context(program.client, program.group);
}

long count(const std::vector<std::string> &words, const std::string &word) {
    return std::count(words.begin(), words.end(), word);
}

} // namespace

// ---- Vulkan, then CUDA ----

TEST(the_gpu_is_not_in_use_before_the_program_creates_a_vulkan_device) {
    Process process(with_quota(20));
    Replay  replay(process, kVulkanThenCuda);
    replay.until(vulkan_creates_a_group, kOwnGroups + 1); // the first one for the device
    CHECK_EQ(process.session.uses_gpu(), false);
    replay.until(vulkan_creates_a_compute_object, kVulkanThenCuda.compute_objects);
    CHECK_EQ(process.session.uses_gpu(), true);
}

TEST(cuda_joins_the_recorded_graphics_context) {
    Process process(with_quota(20));
    Replay  replay(process, kVulkanThenCuda);
    CHECK_EQ(process.kernel.environment_variable("__GL_B9397F2F"), "0");
    CHECK_EQ(process.status().sharing, CULKAN_WAITING);
    CHECK_EQ(process.status().partition, CULKAN_WAITING);

    replay.until(vulkan_creates_a_compute_object, kVulkanThenCuda.compute_objects);
    CHECK_EQ(process.status().sharing, CULKAN_WAITING);
    CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
    CHECK_EQ(process.kernel.changes.size(), 1u);

    replay.until(cuda_selects_an_interruption);
    CHECK_EQ(process.status().sharing, CULKAN_ACTIVE);
    CHECK_EQ(process.status().channels, 8u);
    CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
    CHECK_EQ(process.kernel.shared_channels(), 8);

    const Changes changes = count_changes(process.kernel);
    CHECK_EQ(changes.depth_culling, 1);
    CHECK_EQ(changes.subcontexts, 1);
    CHECK_EQ(changes.channels, 8);
    CHECK_EQ(process.kernel.answered.size(), 2u); // CUDA's start, and its interruption

    // Culkan sends the mode at the start, and again when CUDA starts. Everything else are quotas.
    const FakeContext context = context_of(process, kVulkanThenCuda);
    CHECK_EQ(context.commands.at(0), "object c9c0");
    CHECK_EQ(context.commands.at(1), "inter-SM");
    CHECK_EQ(count(context.commands, "inter-SM"), 2);
    CHECK_EQ(static_cast<size_t>(count(context.commands, "quota 20")), context.commands.size() - 3);

    replay.until(vulkan_frees_a_group);
    CHECK_EQ(process.status().sharing, CULKAN_INACTIVE);
    CHECK_EQ(process.status().sharing_reason, CULKAN_GRAPHICS_CLOSED);
    CHECK_EQ(process.status().partition, CULKAN_WAITING);

    replay.to_the_end();
    CHECK_EQ(process.kernel.leftovers(), "");
}

TEST(nothing_changes_in_a_recording_if_everything_is_off) {
    for (const Program &program : kAll) {
        Process process(without_sharing());
        Replay  replay(process, program);
        replay.until(cuda_selects_an_interruption);
        CHECK_EQ(process.status().sharing, CULKAN_OFF);
        CHECK_EQ(process.status().partition, CULKAN_OFF);
        CHECK_EQ(process.kernel.leftovers(), "");

        replay.to_the_end();
        CHECK(process.kernel.changes.empty());
        CHECK(process.kernel.answered.empty());
        CHECK(process.kernel.environment.empty());
    }
}

TEST(sharing_works_without_partitioning) {
    for (const Program &program : kAll) {
        Process process;
        Replay  replay(process, program);
        replay.until(cuda_selects_an_interruption);
        CHECK_EQ(process.status().sharing, CULKAN_ACTIVE);
        CHECK_EQ(process.status().partition, CULKAN_OFF);
        CHECK_EQ(process.kernel.shared_channels(), 8);
        CHECK(context_of(process, program).commands.empty());
        CHECK_EQ(count(process.kernel.own_calls, "create c56f"), 0);

        replay.to_the_end();
        CHECK_EQ(process.kernel.leftovers(), "");
    }
}

TEST(partitioning_works_without_sharing) {
    for (const Program &program : kAll) {
        Process process(without_sharing(with_quota(20)));
        Replay  replay(process, program);
        replay.until(cuda_selects_an_interruption);
        CHECK_EQ(process.status().sharing, CULKAN_OFF);
        CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
        CHECK_EQ(context_of(process, program).quota, 20u);

        replay.to_the_end();
        CHECK(process.kernel.changes.empty());
        CHECK(process.kernel.answered.empty());
        CHECK_EQ(process.kernel.leftovers(), "");
    }
}

TEST(partitioning_can_be_switched_on_while_a_recorded_program_runs) {
    Process process;
    Replay  replay(process, kVulkanThenCuda);
    replay.until(cuda_selects_an_interruption);
    CHECK_EQ(process.session.set_quota(30), 30);
    CHECK_EQ(process.status().partition, CULKAN_WAITING);
    process.kernel.run_gpu();
    CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
    CHECK_EQ(count(context_of(process, kVulkanThenCuda).commands, "inter-SM"), 1);

    // Until Vulkan frees its context, it frees the start commands of its three queues, and one more
    // piece of memory from when it set them up.
    replay.until([](const RecordedEvent &event) {
        const auto *args = arguments_of<FreeArgs>(event);
        return args && event.caller == Caller::Graphics && args->object == 0x63;
    });
    const FakeContext context = context_of(process, kVulkanThenCuda);
    CHECK_EQ(count(context.commands, "inter-SM"), 1 + 4);
    CHECK_EQ(context.mode, CULKAN_INTER_SM);
    CHECK_EQ(context.quota, 30u);
    CHECK_EQ(process.status().partition, CULKAN_ACTIVE);

    replay.to_the_end();
    CHECK_EQ(process.kernel.leftovers(), "");
}

TEST(a_normal_run_prints_nothing) {
    for (const Program &program : kAll) {
        Process    process(with_quota(20));
        LogCapture log(LogLevel::Error);
        Replay(process, program).to_the_end();
        CHECK_EQ(log.text(), "");
    }
}

// In the other tests, the GPU is done with everything before the next call. Here it takes its time.
TEST(the_recordings_also_work_if_the_gpu_is_not_always_ready) {
    for (const Program &program : kAll) {
        Process process;
        process.kernel.start_gpu();
        Replay replay(process, program, Replay::Gpu::WorksByItself);
        replay.until(vulkan_creates_a_compute_object);
        process.session.set_quota(20);
        replay.until(cuda_selects_an_interruption);
        while (process.status().partition != CULKAN_ACTIVE) std::this_thread::yield();
        CHECK_EQ(context_of(process, program).quota, 20u);
        CHECK_EQ(process.kernel.shared_channels(), 8);
        replay.to_the_end();
        CHECK_EQ(process.kernel.leftovers(), "");
    }
}

// ---- Both of them twice ----

TEST(partitioning_that_is_switched_on_later_lasts_for_the_next_vulkan_device) {
    for (const Program &program : kRestarts) {
        Process process;
        Replay  replay(process, program);
        replay.until(vulkan_creates_a_compute_object, program.compute_objects);
        process.session.set_quota(20);
        process.kernel.run_gpu();
        CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
        replay.until(vulkan_frees_a_group);
        CHECK_EQ(process.status().partition, CULKAN_WAITING);
        CHECK_EQ(process.kernel.leftovers(), "");

        // Vulkan's driver may have set the mode of the new context before Culkan's channel opens.
        replay.until(vulkan_creates_a_compute_object, program.compute_objects);
        CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
        CHECK_EQ(context_of(process, program).commands[1], "inter-SM");
        CHECK_EQ(count(context_of(process, program).commands, "inter-SM"), 1);
        CHECK_EQ(context_of(process, program).quota, 20u);
        replay.to_the_end();
        CHECK_EQ(process.kernel.leftovers(), "");
    }
}

TEST(sharing_goes_on_after_vulkan_and_cuda_restart) {
    for (const Program &program : kRestarts) {
        Process process(with_quota(20));
        Replay  replay(process, program);
        replay.until(vulkan_creates_a_compute_object, program.compute_objects);
        CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
        replay.until(vulkan_frees_a_group);
        CHECK_EQ(process.status().sharing, CULKAN_WAITING);
        CHECK_EQ(process.status().partition, CULKAN_WAITING);
        CHECK_EQ(process.kernel.leftovers(), "");

        replay.until(vulkan_creates_a_compute_object, program.compute_objects);
        CHECK_EQ(process.status().partition, CULKAN_ACTIVE);

        for (int start = 1; start <= 2; start++) {
            replay.until(cuda_selects_an_interruption);
            CHECK_EQ(process.status().sharing, CULKAN_ACTIVE);
            CHECK_EQ(process.status().channels, 8u);
            CHECK_EQ(process.kernel.shared_channels(), 8);
            CHECK_EQ(context_of(process, program).quota, 20u);
            if (start == 2) break;
            replay.until(cuda_gives_up_its_address_space);
            CHECK_EQ(process.status().sharing, CULKAN_WAITING);
            CHECK_EQ(process.status().channels, 0u);
        }
        const Changes changes = count_changes(process.kernel);
        CHECK_EQ(changes.depth_culling, 2);
        CHECK_EQ(changes.subcontexts, 2);
        CHECK_EQ(changes.channels, 16);
        CHECK_EQ(process.kernel.answered.size(), 4u);

        replay.to_the_end();
        CHECK_EQ(process.kernel.leftovers(), "");
    }
}

// Tests Culkan as a whole. libculkan.so is loaded into this program, as it would be into any other one, and
// libraries with the names of CUDA and of Vulkan's driver make the calls from the recordings. The culkan
// tool is the real one, too. Only NVIDIA's kernel driver and the GPU are stand-ins.
#include "behind_culkan.h"
#include "culkan/culkan.h"
#include "drivers/nvgpu/fake_nvgpu.h"
#include "drivers/rm/fake_kernel.h"
#include "platform/helpers.h"
#include "recording.h"
#include "run_program.h"
#include "temporary_folder.h"
#include "test.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <dlfcn.h>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <utility>
#include <vector>

using culkan::Caller;
using test::contains;
using test::RecordedEvent;

namespace {

template <typename Function> Function *find_in(void *library, const char *name) {
    void *found = dlsym(library, name);
    if (!found) throw std::runtime_error(name + std::string("() is missing. Is libculkan.so preloaded?"));
    return reinterpret_cast<Function *>(found);
}

// A function of culkan.h. This program is not linked with the library, which is preloaded.
#define CULKAN(function) find_in<decltype(function)>(RTLD_DEFAULT, #function)

culkan_status_t status() {
    culkan_status_t status{};
    CHECK_EQ(CULKAN(culkan_get_status)(0, &status), 0);
    return status;
}

// ---- The program ----

// One of the libraries that tests/platform builds. They make calls, and have the names of NVIDIA's libraries.
class Library {
public:
    explicit Library(const std::string &name)
        : library_(dlopen((CALLING_LIBRARIES "/" + name).c_str(), RTLD_NOW)) {}

    int ioctl(int file, unsigned long request, void *arguments) const {
        return find_in<int(int, unsigned long, void *)>(library_, "call_ioctl")(file, request, arguments);
    }
    int close(int file) const { return find_in<int(int)>(library_, "call_close")(file); }

private:
    void *const library_;
};

// Makes the calls from a recording, each from the library that it came from. So they go through the hooks.
class Program : public culkan::Driver {
public:
    int on_call(const culkan::DriverCall &call) override {
        const Library &library = call.caller == Caller::Cuda       ? cuda_
                                 : call.caller == Caller::Graphics ? vulkan_
                                                                   : jetson_;
        return library.ioctl(call.file, call.request, call.arguments);
    }
    void            on_close(int file) override { cuda_.close(file); }
    void            partition_changed() override {}
    PartitionStatus partition_status(const culkan::Gpu &) override { return {}; }

private:
    const Library cuda_{"libcuda.so.0"}, vulkan_{"libnvidia-eglcore.so.0"}, jetson_{"libnvrm_gpu.so"};
};

// The events up to the last one for which this is true, and those after it.
using Halves = std::pair<std::vector<RecordedEvent>, std::vector<RecordedEvent>>;
Halves split_after_last(const char *recording, bool (*is_it)(const RecordedEvent &)) {
    const std::vector<RecordedEvent> all    = test::load_recording(recording);
    const auto                       middle = std::find_if(all.rbegin(), all.rend(), is_it).base();
    return {{all.begin(), middle}, {middle, all.end()}};
}

// A program on an RTX 4090. It starts Vulkan and then CUDA, and destroys the Vulkan device in the end.
struct OnDesktop {
    void start() {
        kernel.start_gpu();
        kernel.play(program, events.first);
    }
    void end() {
        kernel.play(program, events.second);
        for (int file = 0; file < kFirstRealFile; file++) { // The recording ends before the program does.
            if (kernel.path_of(file).empty()) continue;
            program.on_close(file);
            kernel.close_for_program(file);
        }
    }
    test::FakeContext graphics_context() { return kernel.context(0xc1d0cf4c, 0xcef80003); }

    static bool is_from_cuda(const RecordedEvent &event) {
        return event.kind == RecordedEvent::Kind::Call && event.caller == Caller::Cuda;
    }

    test::FakeKernel kernel;
    Program          program;
    const Halves     events = split_after_last("rtx4090-610.43.02-vulkan-then-cuda.txt", is_from_cuda);
};

// The same on a Jetson AGX Orin.
struct OnJetson {
    static constexpr int kVulkansGroup = 21;

    OnJetson() {
        nvgpu.lowest_file                = kLastRealFile + 1;
        nvgpu.first_subcontext_of_culkan = 32; // The lower ones have been taken in the recording.
    }
    void start() { nvgpu.play_events(program, events.first); }
    void end() { nvgpu.play_events(program, events.second); }

    // This is one of the last calls with which CUDA creates a context.
    static bool is_end_of_cudas_start(const RecordedEvent &event) {
        return event.request == culkan::nvgpu::kSetCacheWays;
    }

    test::FakeNvgpu nvgpu;
    Program         program;
    const Halves    events = split_after_last("orin-540.4.0-restart.txt", is_end_of_cudas_start);
};

// Runs `body` in a process that finds this kernel driver, and in which Culkan starts with these settings.
bool run_with(culkan::Platform &driver, const test::Variables &settings, const std::function<bool()> &body) {
    unsetenv("__GL_B9397F2F"); // Culkan has set it when this program started.
    for (const auto &[name, value] : settings) setenv(name.c_str(), value.c_str(), 1);
    const bool passed = test::in_child([&] { // Culkan starts over in the child of a fork().
        while (open("/dev/null", O_RDONLY | O_CLOEXEC) < kFirstRealFile) {}
        put_behind_culkan(&driver);
        return body();
    });
    for (const auto &[name, value] : settings) unsetenv(name.c_str());
    return passed;
}

template <typename Condition> bool soon(Condition is_true) {
    for (int i = 0; i < 2000 && !is_true(); i++) usleep(1000);
    return is_true();
}

// Starts the culkan tool. This program has the library preloaded, but the tool should not.
test::Finished run_tool(std::vector<std::string> words, const test::Variables &variables = {}) {
    words.insert(words.begin(), {"env", "-u", "LD_PRELOAD", CULKAN_TOOL});
    return test::run(words, variables);
}

} // namespace

// ---- Both kernel drivers ----

TEST(on_a_desktop_cuda_shares_and_has_a_quota) {
    OnDesktop desktop;
    CHECK(run_with(desktop.kernel, {{"CULKAN_QUOTA", "20"}}, [&] {
        desktop.start();
        REQUIRE(desktop.kernel.shared_channels() == 8);
        REQUIRE(status().sharing == CULKAN_ACTIVE);
        REQUIRE(status().channels == 8);
        REQUIRE(soon([] { return status().partition == CULKAN_ACTIVE; }));
        REQUIRE(desktop.graphics_context().quota == 20);
        REQUIRE(getenv("__GL_B9397F2F") == std::string("0"));

        REQUIRE(CULKAN(culkan_set_quota)(60) == 53);
        REQUIRE(soon([&] { return desktop.graphics_context().quota == 53; }));

        desktop.end();
        REQUIRE(status().sharing == CULKAN_WAITING);
        REQUIRE(status().partition == CULKAN_WAITING);
        REQUIRE(desktop.kernel.leftovers().empty());
        return true;
    }));
}

TEST(on_a_jetson_cuda_shares_and_has_a_quota) {
    OnJetson jetson;
    CHECK(run_with(jetson.nvgpu, {{"CULKAN_QUOTA", "3"}}, [&] {
        jetson.start();
        const auto group = jetson.nvgpu.group(OnJetson::kVulkansGroup);
        REQUIRE(status().chip == std::string("GA10B"));
        REQUIRE(status().sharing == CULKAN_ACTIVE);
        REQUIRE(status().channels == 8);
        REQUIRE(status().partition == CULKAN_ACTIVE);
        REQUIRE((group->quota & 0x1ff) == 3);

        jetson.end();
        REQUIRE(status().sharing_reason == CULKAN_GRAPHICS_CLOSED);
        REQUIRE(!jetson.nvgpu.channel_of_culkan(*group));
        return true;
    }));
}

TEST(settings_can_change_while_a_program_starts_and_ends) {
    const auto play_while_quota_changes = [](auto &machine) {
        std::atomic<bool> has_ended = false;
        std::thread       user([&] {
            for (unsigned quota = 1; !has_ended; quota = quota % 53 + 1) {
                CULKAN(culkan_set_quota)(quota);
                CULKAN(culkan_set_mode)(quota % 2 ? CULKAN_INTER_SM : CULKAN_INTRA_SM);
                status();
                usleep(500);
            }
        });
        machine.start();
        const bool was_sharing = status().sharing == CULKAN_ACTIVE;
        machine.end();
        has_ended = true;
        user.join();
        return was_sharing;
    };
    OnDesktop desktop;
    CHECK(run_with(desktop.kernel, {}, [&] {
        REQUIRE(play_while_quota_changes(desktop));
        REQUIRE(desktop.kernel.leftovers().empty());
        return true;
    }));
    OnJetson jetson;
    CHECK(run_with(jetson.nvgpu, {}, [&] {
        REQUIRE(play_while_quota_changes(jetson));
        return true;
    }));
}

TEST(if_everything_is_off_nothing_changes) {
    OnDesktop desktop;
    CHECK(run_with(desktop.kernel, {{"CULKAN_SHARE", "0"}}, [&] {
        desktop.start();
        desktop.end();
        REQUIRE(desktop.kernel.changes.empty());
        REQUIRE(desktop.kernel.answered.empty());
        REQUIRE(desktop.kernel.leftovers().empty());
        REQUIRE(!getenv("__GL_B9397F2F"));
        return true;
    }));
}

// ---- The culkan tool ----

TEST(the_culkan_tool_reads_and_changes_a_running_program) {
    const test::TemporaryFolder folder;
    mkdir(folder.file("culkan").c_str(), 0700);
    OnDesktop desktop;
    CHECK(run_with(desktop.kernel, {{"CULKAN_SOCKET", folder.file("culkan/%p")}}, [&] {
        const auto tool = [&](const std::vector<std::string> &words) {
            return run_tool(words, {{"XDG_RUNTIME_DIR", folder.path()}}).output;
        };
        REQUIRE(contains(tool({"status"}), "no program that was started with culkan run is using a GPU"));
        desktop.start();
        CHECK_EQ(tool({"status"}), "whole_tests (process " + std::to_string(getpid()) +
                                       ")\n\n"
                                       "GPU           AD102 at 0000:01:00.0, with 64 TPCs in 11 GPCs\n"
                                       "Sharing       active: CUDA runs in Vulkan's context, with 8 channels\n"
                                       "Partitioning  off: NVIDIA's driver makes its own choices\n");

        REQUIRE(contains(tool({"set-quota", "100"}), "Quota         53 TPCs while the GPU also renders"));
        REQUIRE(soon([&] { return desktop.graphics_context().quota == 53; }));
        tool({"set-cap", "always"});
        tool({"set-mode", std::to_string(getpid()), "intra-sm"});
        REQUIRE(soon([&] { return desktop.graphics_context().mode == CULKAN_INTRA_SM; }));
        REQUIRE(desktop.graphics_context().cap == CULKAN_CAP_ALWAYS);
        REQUIRE(soon([&] { return contains(tool({"status"}), "Partitioning  active"); }));
        REQUIRE(contains(tool({"status"}), "Mode          intra-sm"));

        desktop.end();
        REQUIRE(contains(tool({"status"}), "Sharing       waiting"));
        return true;
    }));
}

TEST(culkan_run_starts_a_program_with_the_library_and_its_settings) {
    const auto run = [](std::vector<std::string> words) {
        const test::TemporaryFolder folder;
        words.insert(words.begin(), "run");
        words.push_back(PRINT_STATUS);
        return run_tool(words, {{"XDG_RUNTIME_DIR", folder.path()}}).output;
    };
    CHECK_EQ(run({}), "sharing 1, partition 0, mode 1, quota 0, cap 0\n");
    CHECK_EQ(run({"--no-share", "--quota", "20", "--cap", "always"}),
             "sharing 0, partition 1, mode 1, quota 20, cap 1\n");
}

TEST(ordinary_programs_do_not_notice_that_culkan_run_has_started_them) {
    const test::TemporaryFolder folder;
    const test::Variables       variables = {{"XDG_RUNTIME_DIR", folder.path()}};
    for (const char *script : {"echo one | tr a-z A-Z; (echo two; exit 4)", "ls -l /usr", "kill -TERM $$"}) {
        const test::Finished alone = test::run({"env", "-u", "LD_PRELOAD", "sh", "-c", script});
        const test::Finished ran   = run_tool({"run", "sh", "-c", script}, variables);
        CHECK_EQ(ran.output, alone.output);
        CHECK_EQ(ran.exit_status, alone.exit_status);
        CHECK_EQ(ran.signal, alone.signal);
    }
}

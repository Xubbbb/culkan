#include "checks.h"
#include "culkan-record/calls.h"
#include "culkan-record/recorder.h"
#include "recording.h"
#include "run_program.h"
#include "temporary_folder.h"
#include "test.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <thread>

using namespace culkan::record;
using culkan::Caller;
using test::RecordedEvent;
using test::expect_contains;

namespace {

constexpr unsigned long rm_call(unsigned number, size_t size) {
    return _IOC(_IOC_READ | _IOC_WRITE, 'F', number, size);
}
constexpr unsigned long nvgpu_call(char type, unsigned number, size_t size) {
    return _IOC(_IOC_READ | _IOC_WRITE, type, number, size);
}

constexpr char kRm[]    = "/dev/nvidiactl";
constexpr char kUvm[]   = "/dev/nvidia-uvm";
constexpr char kNvgpu[] = "/dev/nvgpu/igpu0/ctrl";
constexpr char kGroup[] = "anon_inode:nvgpu-17000000.gpu-tsg12";

// NVOS64_PARAMETERS, with which an object is created.
struct CreateObject {
    uint32_t client = 0, parent = 0, object = 0, object_class = 0;
    void    *parameters = nullptr;
    void    *rights     = nullptr;
    uint32_t unused[4]  = {};
};

// NVOS54_PARAMETERS, for a control call.
struct Control {
    uint32_t client = 0, object = 0, command = 0, flags = 0;
    void    *parameters      = nullptr;
    uint32_t parameters_size = 0, status = 0;
};

// The size of each piece of memory that belongs to a call.
std::vector<size_t> sizes(const std::vector<Memory> &memory) {
    std::vector<size_t> all;
    for (const Memory &m : memory) all.push_back(m.bytes.size());
    return all;
}
using Sizes = std::vector<size_t>;

// A recorder that writes into a file.
class Recording {
public:
    Recorder recorder{[this](const std::string &text) {
        std::ofstream(file, std::ios::app) << text;
        errno = EXDEV; // Writing to a file can change it.
    }};

    std::vector<RecordedEvent> events() const { return test::load_recording(file); }
    std::string                text() const {
        std::ostringstream all;
        all << std::ifstream(file).rdbuf();
        return all.str();
    }

private:
    test::TemporaryFolder folder_;
    const std::string     file = folder_.file("recording.txt");
};

constexpr auto kSucceeds = [] { return 0; };

} // namespace

// ---- Which files matter ----

TEST(the_files_of_both_drivers_are_recorded) {
    for (const char *path :
         {"/dev/nvidiactl", "/dev/nvidia0", "/dev/nvidia-uvm", "/dev/nvidia-modeset", "/dev/nvgpu/igpu0/ctrl",
          "anon_inode:nvgpu-17000000.gpu-tsg12", "anon_inode:nvhost-17000000.gpu-fd13"})
        CHECK(is_driver_file(path));
    for (const char *path : {"", "/dev/null", "/dev/dri/card0", "/home/me/dev/nvidia0",
                             "anon_inode:[eventfd]", "socket:[4711]"})
        CHECK(!is_driver_file(path));
}

// ---- Which memory belongs to a call ----

TEST(only_calls_that_a_backend_looks_at_have_their_arguments_recorded) {
    std::vector<uint8_t> arguments(256);
    for (const unsigned number : {0x29, 0x2a, 0x2b, 0x34, 0x4a, 0x57})
        CHECK(sizes(copy_memory(kRm, rm_call(number, 48), arguments.data())) == Sizes({48}));
    CHECK(copy_memory(kRm, rm_call(0xc8, 48), arguments.data()).empty());
    CHECK(copy_memory("/dev/nvidia-modeset", nvgpu_call('m', 0x29, 16), arguments.data()).empty());
    CHECK(copy_memory(kRm, rm_call(0x29, 16), nullptr).empty());
}

TEST(the_parameters_of_objects_that_matter_are_recorded) {
    std::vector<uint8_t> parameters(400);
    CreateObject         create;
    create.parameters    = parameters.data();
    const auto sizes_for = [&](uint32_t object_class) {
        create.object_class = object_class;
        return sizes(copy_memory(kRm, rm_call(0x2b, sizeof create), &create));
    };
    CHECK(sizes_for(0x0080) == Sizes({48, 56}));
    CHECK(sizes_for(0x2080) == Sizes({48, 4}));
    CHECK(sizes_for(0xa06c) == Sizes({48, 20}));
    CHECK(sizes_for(0x9067) == Sizes({48, 12}));
    CHECK(sizes_for(0xc46f) == Sizes({48, 376})); // a channel on Turing
    CHECK(sizes_for(0xc56f) == Sizes({48, 376})); // and on Ampere and Ada
    CHECK(sizes_for(0xc9c0) == Sizes({48}));      // a compute object

    create.parameters = nullptr;
    CHECK(sizes_for(0x0080) == Sizes({48}));
}

TEST(a_call_with_fewer_arguments_than_expected_does_no_harm) {
    std::vector<uint8_t> arguments(8);
    CHECK(sizes(copy_memory(kRm, rm_call(0x2a, 8), arguments.data())) == Sizes({8}));
    CHECK(sizes(copy_memory(kRm, rm_call(0x2b, 8), arguments.data())) == Sizes({8}));
    CHECK(sizes(copy_memory(kNvgpu, nvgpu_call('G', 5, 8), arguments.data())) == Sizes({8}));
}

TEST(the_name_of_the_process_is_not_recorded) {
    struct { uint32_t client, process; char name[100]; } parameters = {0, 4711, "secret-project"};
    CreateObject create;
    create.parameters = &parameters;
    for (const uint32_t client_class : {0x0000, 0x0001, 0x0041}) {
        create.object_class = client_class;
        CHECK(sizes(copy_memory(kRm, rm_call(0x2b, sizeof create), &create)) == Sizes({48}));
    }
}

TEST(the_parameters_of_control_calls_that_matter_are_recorded) {
    std::vector<uint8_t> parameters(64);
    Control              control;
    control.parameters      = parameters.data();
    control.parameters_size = 24;
    const auto sizes_for = [&](uint32_t command) {
        control.command = command;
        return sizes(copy_memory(kRm, rm_call(0x2a, sizeof control), &control));
    };
    CHECK(sizes_for(0x20801208) == Sizes({32, 24}));
    CHECK(sizes_for(0x20801210) == Sizes({32, 24}));
    CHECK(sizes_for(0xa06c0101) == Sizes({32, 24}));
    CHECK(sizes_for(0x2080014a) == Sizes({32})); // This one returns the GPU's UUID.

    control.parameters_size = UINT32_MAX;
    CHECK(sizes_for(0x20801208) == Sizes({32}));
}

TEST(calls_for_unified_memory_have_sizes_of_their_own) {
    std::vector<uint8_t> arguments(64);
    CHECK(sizes(copy_memory(kUvm, 25, arguments.data())) == Sizes({32}));
    CHECK(sizes(copy_memory(kUvm, 26, arguments.data())) == Sizes({20}));
    CHECK(copy_memory(kUvm, 27, arguments.data()).empty());
    CHECK(copy_memory(kUvm, 0x30000001, arguments.data()).empty());
}

TEST(on_jetson_the_arguments_are_as_large_as_the_request_says) {
    std::vector<uint8_t>    arguments(256);
    constexpr unsigned long kOpenGroup = nvgpu_call('G', 9, 24), kBindChannel = nvgpu_call('T', 11, 32);
    constexpr unsigned long kEnable    = _IO('T', 3); // This has no arguments.
    CHECK(sizes(copy_memory(kNvgpu, kOpenGroup, arguments.data())) == Sizes({24}));
    CHECK(sizes(copy_memory(kGroup, kBindChannel, arguments.data())) == Sizes({32}));
    CHECK(copy_memory(kGroup, kEnable, nullptr).empty());
}

TEST(on_jetson_the_arrays_that_arguments_point_to_are_recorded) {
    std::vector<uint8_t> buffer(400);
    const auto           sizes_for = [](unsigned long request, const auto &arguments) {
        return sizes(copy_memory(kNvgpu, request, &arguments));
    };

    // These begin with the size of the array in bytes, or, for the settings of channels, with their number.
    struct { uint64_t size; void *array; } described = {328, buffer.data()};
    for (const unsigned number : {5, 10, 26, 38, 43, 44})
        CHECK(sizes_for(nvgpu_call('G', number, 16), described) == Sizes({16, 328}));
    struct { uint32_t count, flags; void *channels; } settings = {3, 1, buffer.data()};
    CHECK(sizes_for(nvgpu_call('G', 40, 16), settings) == Sizes({16, 3 * 4}));

    // And these begin with the pointer.
    struct { void *array; uint32_t count, unused[3]; } listed = {buffer.data(), 5, {}};
    CHECK(sizes_for(nvgpu_call('A', 8, 16), listed) == Sizes({16, 5}));
    CHECK(sizes_for(nvgpu_call('A', 14, 16), listed) == Sizes({16, 5 * 40}));
    CHECK(sizes_for(nvgpu_call('H', 107, 24), listed) == Sizes({24, 5 * 8}));

    struct { void *unmaps, *maps; uint32_t unmap_count, map_count; uint64_t reserved; } batch = {
        buffer.data(), buffer.data(), 3, 2, 0};
    const std::vector<Memory> memory = copy_memory(kNvgpu, nvgpu_call('A', 11, 32), &batch);
    CHECK(sizes(memory) == Sizes({32, 3 * 8, 2 * 40}));
    CHECK_EQ(memory[1].pointer_at, 0);
    CHECK_EQ(memory[2].pointer_at, 8);
    batch.unmap_count = 0;
    CHECK(sizes(copy_memory(kNvgpu, nvgpu_call('A', 11, 32), &batch)) == Sizes({32, 80}));
}

TEST(on_jetson_the_size_of_mapped_memory_is_recorded) {
    // This begins like NVGPU_AS_IOCTL_MAP_BUFFER_EX. The arguments only say which file is mapped.
    struct { uint32_t flags, kinds; int32_t memory; uint32_t unused[7]; } map = {};
    map.memory = memfd_create("memory", MFD_CLOEXEC);
    CHECK_EQ(ftruncate(map.memory, 12288), 0);

    Recording  recording;
    const auto recorded_size = [&](const char *path, unsigned long request) {
        recording.recorder.call({Caller::Other, 7, path, request, &map}, kSucceeds);
        return recording.events().back().size;
    };
    constexpr char kAddressSpace[] = "anon_inode:nvhost-ga10b-fd7";
    CHECK_EQ(recorded_size(kAddressSpace, nvgpu_call('A', 7, 40)), 12288u);
    CHECK_EQ(recorded_size(kAddressSpace, nvgpu_call('A', 14, 40)), 0u); // This is another call,
    CHECK_EQ(recorded_size(kRm, nvgpu_call('A', 7, 40)), 0u);            // and this another driver.
    close(map.memory);
    CHECK_EQ(recorded_size(kAddressSpace, nvgpu_call('A', 7, 40)), 0u);
}

TEST(a_wrong_pointer_does_not_crash_the_program) {
    void *nowhere = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(copy_memory(kRm, rm_call(0x29, 16), nowhere).empty());
    CreateObject create;
    create.object_class = 0x80;
    create.parameters   = nowhere;
    CHECK(sizes(copy_memory(kRm, rm_call(0x2b, sizeof create), &create)) == Sizes({48}));
    munmap(nowhere, 4096);
}

// ---- The recording ----

TEST(a_recording_starts_with_the_driver_and_the_command) {
    CHECK_EQ(heading("610.43.02", {"/home/me/app", "--scene", "/home/me/a b.gltf"}, "/home/me"),
             "# Driver 610.43.02\n# Command: ~/app --scene ~/a b.gltf\n");
    CHECK_EQ(heading("540.4.0", {"sh", "-c", "one\ntwo"}, ""),
             "# Driver 540.4.0\n# Command: sh -c one two\n");
    CHECK_EQ(heading("540.4.0", {"/app"}, "/"), "# Driver 540.4.0\n# Command: /app\n");
}

TEST(a_call_can_be_read_back_as_it_happened) {
    Recording            recording;
    uint32_t             parameters[14] = {5};
    CreateObject         create;
    create.client       = 0xc1d00001;
    create.object_class = 0x80;
    create.parameters   = parameters;

    const int result = recording.recorder.call(
        {Caller::Graphics, 7, "/dev/nvidiactl", rm_call(0x2b, sizeof create), &create}, [&] {
            create.object = 0xcaf00001;
            parameters[1] = 6;
            return 0;
        });
    CHECK_EQ(result, 0);
    recording.recorder.close(7, "/dev/nvidiactl");

    const std::vector<RecordedEvent> events = recording.events();
    CHECK_EQ(events.size(), 3u);
    CHECK(events[0].kind == RecordedEvent::Kind::File);
    CHECK_EQ(events[0].file, 7);
    CHECK_EQ(events[0].path, "/dev/nvidiactl");
    CHECK(events[1].kind == RecordedEvent::Kind::Call);
    CHECK(events[1].caller == Caller::Graphics);
    CHECK_EQ(events[1].file, 7);
    CHECK_EQ(events[1].request, rm_call(0x2b, sizeof create));
    CHECK_EQ(events[1].result, 0);
    CHECK_EQ(events[1].error, 0);
    CHECK(events[2].kind == RecordedEvent::Kind::Close);
    CHECK_EQ(events[2].file, 7);

    CHECK_EQ(events[1].memory.size(), 2u);
    const RecordedEvent::Memory &arguments = events[1].memory[0], &pointed = events[1].memory[1];
    CHECK_EQ(arguments.pointer_at, -1);
    CHECK_EQ(arguments.before[8], 0);
    CHECK_EQ(arguments.after[8], 1);
    CHECK_EQ(arguments.after.size(), sizeof create);
    CHECK_EQ(pointed.pointer_at, 16);
    CHECK_EQ(pointed.before[0], 5);
    CHECK_EQ(pointed.before[4], 0);
    CHECK_EQ(pointed.after[4], 6);
}

TEST(memory_that_did_not_change_is_written_once) {
    Recording recording;
    uint8_t   arguments[16] = {1};
    recording.recorder.call({Caller::Cuda, 3, kRm, rm_call(0x29, 16), arguments}, kSucceeds);
    CHECK_EQ(recording.text(), "file 3 /dev/nvidiactl\n"
                               "call cuda 3 c0104629 0 0\n"
                               "  in 01000000000000000000000000000000\n");
}

TEST(the_program_gets_the_result_and_the_errno_of_the_kernel) {
    Recording recording;
    uint8_t   arguments[16] = {};
    errno                   = 5;
    int seen                = 0;
    // The recorder cannot read the arguments of the first call, which also changes errno.
    void *const nowhere = reinterpret_cast<void *>(1);
    const int   failed  = recording.recorder.call({Caller::Cuda, 3, kRm, rm_call(0x29, 16), nowhere}, [&] {
        seen  = errno;
        errno = EPERM;
        return -1;
    });
    CHECK_EQ(errno, EPERM);
    CHECK_EQ(failed, -1);
    CHECK_EQ(seen, 5);

    errno = 5;
    CHECK_EQ(recording.recorder.call({Caller::Cuda, 3, kRm, rm_call(0x29, 16), arguments}, kSucceeds), 0);
    CHECK_EQ(errno, 5);
    recording.recorder.close(3, kRm);
    CHECK_EQ(errno, 5);

    const std::vector<RecordedEvent> events = recording.events();
    CHECK_EQ(events[1].result, -1);
    CHECK_EQ(events[1].error, EPERM);
    CHECK_EQ(events[2].error, 0);
}

TEST(a_file_is_introduced_again_when_its_number_stands_for_another_one) {
    Recording  recording;
    const auto call = [&](int file, const char *path) {
        recording.recorder.call({Caller::Cuda, file, path, rm_call(1, 0), nullptr}, kSucceeds);
    };
    call(3, "/dev/nvidiactl");
    call(3, "/dev/nvidiactl");
    call(3, "/dev/nvidia0"); // for example after dup2()
    recording.recorder.close(3, "/dev/nvidia0");
    call(3, "/dev/nvidia0");
    recording.recorder.close(4, "anon_inode:nvgpu-gpu-tsg4"); // never used before
    CHECK_EQ(recording.text(), "file 3 /dev/nvidiactl\n"
                               "call cuda 3 c0004601 0 0\n"
                               "call cuda 3 c0004601 0 0\n"
                               "file 3 /dev/nvidia0\n"
                               "call cuda 3 c0004601 0 0\n"
                               "close 3\n"
                               "file 3 /dev/nvidia0\n"
                               "call cuda 3 c0004601 0 0\n"
                               "file 4 anon_inode:nvgpu-gpu-tsg4\n"
                               "close 4\n");
}

TEST(the_ids_of_the_gpus_are_replaced_but_can_still_be_told_apart) {
    Recording  recording;
    const auto register_gpu = [&](uint8_t uuid) {
        uint8_t arguments[32]; // the UUID and 16 other bytes
        std::memset(arguments, uuid, 16);
        std::memset(arguments + 16, 0x11, 16);
        recording.recorder.call({Caller::Cuda, 3, kUvm, 25, arguments}, kSucceeds);
        CHECK_EQ(arguments[0], uuid); // The program does not notice.
    };
    register_gpu(0x52);
    register_gpu(0x88);
    register_gpu(0x52);

    const std::vector<RecordedEvent> events = recording.events();
    const auto                       id     = [&](size_t event) {
        std::vector<uint8_t> bytes = events[event].memory[0].before;
        bytes.resize(16);
        return bytes;
    };
    CHECK(id(1) == std::vector<uint8_t>(16, 0xab)); // the same as in the recordings that exist already
    CHECK(id(2) == std::vector<uint8_t>(16, 0xac));
    CHECK(id(3) == id(1));
    CHECK_EQ(events[1].memory[0].before[16], 0x11);
    CHECK(events[1].memory[0].after == events[1].memory[0].before);
}

TEST(the_id_of_a_jetson_is_replaced) {
    Recording            recording;
    std::vector<uint8_t> buffer(328);
    struct { uint64_t size; void *buffer; } arguments = {buffer.size(), buffer.data()};
    const auto                              ask       = [&](unsigned number) {
        std::fill(buffer.begin(), buffer.end(), 0);
        recording.recorder.call({Caller::Other, 3, kNvgpu, nvgpu_call('G', number, 16), &arguments}, [&] {
            std::memset(buffer.data(), 0x77, buffer.size());
            return 0;
        });
    };
    ask(5);
    const RecordedEvent::Memory characteristics = recording.events().at(1).memory.at(1);
    CHECK_EQ(characteristics.before[280], 0);
    CHECK_EQ(characteristics.after[279], 0x77);
    for (size_t i = 280; i < 288; i++) CHECK_EQ(characteristics.after[i], 0xab);
    CHECK_EQ(characteristics.after[288], 0x77);
    CHECK_EQ(buffer[280], 0x77);

    ask(10); // This describes something else, without an id.
    CHECK_EQ(recording.events().at(2).memory.at(1).after[280], 0x77);
}

TEST(several_threads_can_be_recorded) {
    Recording                recording;
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; t++)
        threads.emplace_back([&, t] {
            uint8_t arguments[16] = {static_cast<uint8_t>(t)}; // so that we can see whose call it is
            for (int i = 0; i < 50; i++) {
                recording.recorder.call({Caller::Cuda, 3 + t, kRm, rm_call(0x29, 16), arguments}, kSucceeds);
                recording.recorder.close(3 + t, kRm);
            }
        });
    for (std::thread &thread : threads) thread.join();

    int calls[4] = {};
    for (const RecordedEvent &event : recording.events()) {
        if (event.kind != RecordedEvent::Kind::Call) continue;
        calls[event.file - 3]++;
        CHECK_EQ(event.memory.at(0).before.at(0), event.file - 3);
    }
    for (const int count : calls) CHECK_EQ(count, 50);
}

// ---- Comparison with recordings of a real GPU ----

namespace {

// Passes every call on, through a recorder.
class RecordedBackend : public culkan::Driver {
public:
    RecordedBackend(culkan::Platform &platform, Recorder &recorder)
        : platform_(platform), recorder_(recorder) {}

    int on_call(const culkan::DriverCall &call) override {
        const std::string path = platform_.path_of(call.file);
        return recorder_.call({call.caller, call.file, path, call.request, call.arguments},
                              [&] { return platform_.driver_call(call.file, call.request, call.arguments); });
    }
    void            on_close(int file) override { recorder_.close(file, platform_.path_of(file)); }
    void            partition_changed() override {}
    PartitionStatus partition_status(const culkan::Gpu &) override { return {CULKAN_OFF, CULKAN_NO_REASON}; }

private:
    culkan::Platform &platform_;
    Recorder         &recorder_;
};

class NoCallsOfItsOwn : public test::RecordedPlatform {
    int own_call(int, unsigned long, void *) override { return -1; }
};

// The memory of a call without the pointers in it, which are different whenever it is played.
std::vector<uint8_t> all_memory(const RecordedEvent &event) {
    std::vector<uint8_t> all;
    for (const RecordedEvent::Memory &m : event.memory) {
        all.push_back(static_cast<uint8_t>(m.pointer_at));
        all.insert(all.end(), m.before.begin(), m.before.end());
        all.insert(all.end(), m.after.begin(), m.after.end());
    }
    for (const RecordedEvent::Memory &m : event.memory) {
        if (m.pointer_at < 0) continue;
        const size_t in_before = 1 + static_cast<size_t>(m.pointer_at);
        const size_t in_after  = in_before + event.memory[0].before.size();
        std::memset(&all[in_before], 0, sizeof(void *));
        std::memset(&all[in_after], 0, sizeof(void *));
    }
    return all;
}

} // namespace

TEST(a_recording_of_a_recording_is_the_same) {
    for (const char *name : {"rtx4090-610.43.02-vulkan-then-cuda.txt", "rtx4090-610.43.02-restart.txt",
                             "a800-610.57.04-restart.txt", "orin-540.4.0-restart.txt"}) {
        const std::vector<RecordedEvent> events = test::load_recording(name);
        Recording                        recording;
        NoCallsOfItsOwn                  platform;
        RecordedBackend                  backend(platform, recording.recorder);
        platform.play(backend, events);

        const std::vector<RecordedEvent> again = recording.events();
        CHECK_EQ(again.size(), events.size());
        for (size_t i = 0; i < std::min(events.size(), again.size()); i++) {
            CHECK(again[i].kind == events[i].kind);
            CHECK_EQ(again[i].file, events[i].file);
            CHECK_EQ(again[i].path, events[i].path);
            if (events[i].kind != RecordedEvent::Kind::Call) continue;
            CHECK(again[i].caller == events[i].caller);
            CHECK_EQ(again[i].request, events[i].request);
            CHECK_EQ(again[i].result, events[i].result);
            CHECK_EQ(again[i].error, events[i].error);
            CHECK(all_memory(again[i]) == all_memory(events[i]));
        }
    }
}

// ---- The tool as a whole, with a stand-in for the kernel drivers ----

namespace {

class Record {
public:
    // Runs the stand-in program, without or with the recorder.
    test::Finished alone(const std::vector<std::string> &program) const {
        return test::run(program, {{"LD_PRELOAD", CULKAN_FAKE_DRIVER}});
    }
    test::Finished operator()(const std::vector<std::string> &program, test::Variables variables = {}) const {
        std::vector<std::string> command = {CULKAN_RECORD_TOOL, "-o", file, "--"};
        command.insert(command.end(), program.begin(), program.end());
        variables.insert({"LD_PRELOAD", CULKAN_FAKE_DRIVER});
        return test::run(command, variables);
    }

    bool                       exists() const { return std::filesystem::exists(file); }
    std::vector<RecordedEvent> events() const {
        return exists() ? test::load_recording(file) : std::vector<RecordedEvent>();
    }

    // How many calls there are with this number in the request.
    long calls(unsigned number) const {
        const std::vector<RecordedEvent> all = events();
        return std::count_if(all.begin(), all.end(), [&](const RecordedEvent &event) {
            return event.kind == RecordedEvent::Kind::Call && _IOC_NR(event.request) == number;
        });
    }

    test::TemporaryFolder folder;
    std::string           file = folder.file("recording.txt");
};

} // namespace

TEST(a_recorded_program_behaves_as_it_would_alone) {
    for (const char *task : {"calls", "other-files", "parent-then-child", "child-then-parent", "vfork", "threads",
                             "cancelled", "signals", "library"}) {
        const std::vector<std::string> program = {CULKAN_FAKE_PROGRAM, task, CULKAN_FAKE_LIBRARY};
        const Record                   record;
        const test::Finished           alone    = record.alone(program);
        const test::Finished           recorded = record(program);
        CHECK_EQ(alone.exit_status, 5);
        CHECK_EQ(recorded.exit_status, 5);
        CHECK_EQ(recorded.output, alone.output);
    }
}

TEST(the_calls_of_a_program_are_recorded) {
    Record record;
    record({CULKAN_FAKE_PROGRAM, "calls"});
    const std::vector<RecordedEvent> events = record.events();

    // Three files, five calls and two closes. The third file is still open at the end.
    CHECK_EQ(events.size(), 10u);
    CHECK_EQ(events[0].path, "/dev/nvidiactl");
    CHECK_EQ(events[1].result, -1);
    CHECK_EQ(events[1].error, EPERM);
    CHECK_EQ(events[1].memory.at(0).before.at(3), 4);
    CHECK_EQ(events[2].memory.size(), 2u);
    CHECK_EQ(events[2].memory[1].before[0], 7);
    CHECK_EQ(events[3].path, "/dev/nvidia-uvm");
    CHECK_EQ(events[4].memory[0].before[0], 0xab); // not 0xaa, which was the first byte of the id
    CHECK_EQ(events[5].path, "anon_inode:nvgpu-17000000.gpu-tsg0");
    CHECK_EQ(events[6].memory[0].before[23], 0);
    CHECK_EQ(events[6].memory[0].after[23], 1);
    CHECK(events[7].memory.empty());
    CHECK(events[8].kind == RecordedEvent::Kind::Close);
    CHECK(events[9].kind == RecordedEvent::Kind::Close);

    std::string   line;
    std::ifstream text(record.file);
    std::getline(text, line);
    expect_contains(line, "# Driver ");
    std::getline(text, line);
    expect_contains(line, "# Command: ");
    expect_contains(line, "fake_program calls");
}

TEST(a_container_can_forbid_the_system_call_that_reads_memory) {
    const test::Variables in_a_container = {{"IN_A_CONTAINER", "1"}};
    Record                record;
    record({CULKAN_FAKE_PROGRAM, "calls"}, in_a_container);
    const std::vector<RecordedEvent> events = record.events();
    CHECK_EQ(events.size(), 10u);
    CHECK_EQ(events.at(1).memory.at(0).before.at(3), 4);
    CHECK_EQ(events.at(2).memory.at(1).before.at(0), 7);
    CHECK_EQ(events.at(6).memory.at(0).after.at(23), 1);

    CHECK_EQ(record({CULKAN_FAKE_PROGRAM, "no-arguments"}, in_a_container).exit_status, 5);
    CHECK_EQ(record.events().size(), 2u);
}

TEST(a_program_that_uses_no_driver_leaves_no_recording) {
    Record record;
    record({CULKAN_FAKE_PROGRAM, "other-files"});
    CHECK(!record.exists());
    CHECK_EQ(record({"sh", "-c", "exit 3"}).exit_status, 3);
}

TEST(only_the_first_process_that_uses_a_driver_is_recorded) {
    Record record;
    record({"sh", "-c", CULKAN_FAKE_PROGRAM " other-files; " CULKAN_FAKE_PROGRAM " calls; " //
                        CULKAN_FAKE_PROGRAM " parent-then-child"});
    CHECK_EQ(record.calls(0x29), 1);
    CHECK_EQ(record.calls(1), 0);
}

TEST(a_parent_or_its_child_is_recorded_depending_on_who_uses_a_driver_first) {
    Record parent;
    parent({CULKAN_FAKE_PROGRAM, "parent-then-child"});
    CHECK_EQ(parent.calls(1), 1);
    CHECK_EQ(parent.calls(2), 0);
    CHECK_EQ(parent.calls(3), 1);
    for (const RecordedEvent &event : parent.events()) CHECK(event.kind != RecordedEvent::Kind::Close);

    Record child;
    child({CULKAN_FAKE_PROGRAM, "child-then-parent"});
    CHECK_EQ(child.calls(2), 1);
    CHECK_EQ(child.calls(3), 0);
}

TEST(what_the_child_of_a_vfork_does_with_its_files_is_not_recorded) {
    Record               record;
    const test::Finished finished = record({CULKAN_FAKE_PROGRAM, "vfork"});
    CHECK_EQ(finished.output, "still open: 1\n");
    CHECK_EQ(record.calls(1), 1);
    CHECK_EQ(record.calls(2), 1);
    for (const RecordedEvent &event : record.events()) CHECK(event.kind != RecordedEvent::Kind::Close);
}

TEST(the_library_that_makes_a_call_is_recognized) {
    const auto caller_of_a_call_from = [](const std::string &name) {
        Record            record;
        const std::string library = record.folder.file(name);
        std::filesystem::copy(CULKAN_FAKE_LIBRARY, library);
        CHECK_EQ(record({CULKAN_FAKE_PROGRAM, "library", library}).output, "loaded: 1\n");
        return record.events().at(1).caller;
    };
    CHECK(caller_of_a_call_from("libcuda.so.1") == Caller::Cuda);
    CHECK(caller_of_a_call_from("libnvidia-glcore.so.610.43.02") == Caller::Graphics);
    CHECK(caller_of_a_call_from("libother.so") == Caller::Other);
}

TEST(calls_from_many_threads_are_all_recorded) {
    Record record;
    record({CULKAN_FAKE_PROGRAM, "threads"});
    CHECK_EQ(record.calls(0x34), 400);
}

TEST(a_cancelled_thread_does_not_end_while_its_calls_are_recorded) {
    Record               record;
    const test::Finished finished = record({CULKAN_FAKE_PROGRAM, "cancelled"});
    CHECK_EQ(finished.output, "cancelled: 1\n");
    CHECK_EQ(record.calls(4), 2);
}

#ifndef __SANITIZE_THREAD__ // It adds code to every function that does not allow this.
TEST(threads_can_be_cancelled_at_any_moment) {
    Record               record;
    const test::Finished finished = record({CULKAN_FAKE_PROGRAM, "cancelled-at-any-moment"});
    CHECK_EQ(finished.exit_status, 5);
    CHECK_EQ(finished.output, "cancelled: 300\n");
    CHECK(record.calls(0x34) > 0);
}
#endif

TEST(a_thread_can_end_in_the_middle_of_a_call) {
    // While the thread cleans up, the thread sanitizer thinks that it is still in the signal handler.
    const test::Variables variables = {{"TSAN_OPTIONS", "report_signal_unsafe=0"}};
    Record                record;
    const test::Finished  finished = record({CULKAN_FAKE_PROGRAM, "ended-by-signal"}, variables);
    CHECK_EQ(finished.exit_status, 5);
    CHECK_EQ(finished.output, "ended: 1\n");
    CHECK_EQ(record.calls(1), 1); // The others can still make calls.
}

TEST(signal_handlers_do_not_wait_for_the_call_that_they_interrupt) {
    Record               record;
    const test::Finished finished = record({CULKAN_FAKE_PROGRAM, "signals"});
    CHECK_EQ(finished.output, "no calls left\n");
    CHECK_EQ(record.calls(0x34), 300);
    CHECK_EQ(record.calls(0x2f), 1);
    CHECK_EQ(record.calls(5), 0); // A handler has made this call while the one before was being recorded.
}

TEST(a_call_is_recorded_while_another_thread_loads_a_library) {
    Record               record;
    const test::Finished finished = record({CULKAN_FAKE_PROGRAM, "library", CULKAN_FAKE_LIBRARY});
    CHECK_EQ(finished.output, "loaded: 1\n");
    CHECK_EQ(record.calls(6), 1);
}

TEST(another_library_can_make_calls_before_the_recorder_has_started) {
    // Libraries that are preloaded later start earlier.
    Record               record;
    const test::Finished finished =
        record({CULKAN_FAKE_PROGRAM, "calls"}, {{"LD_PRELOAD", CULKAN_FAKE_DRIVER ":" CULKAN_FAKE_LIBRARY}});
    CHECK_EQ(finished.exit_status, 5);
    CHECK_EQ(record.calls(6), 0); // The library has made this call.
    CHECK_EQ(record.calls(0x29), 1);
}

TEST(if_the_recording_cannot_be_created_the_program_runs_without_it) {
    Record            record;
    const std::string folder = record.folder.file("recordings");
    std::filesystem::create_directory(folder);
    record.file = folder + "/recording.txt";

    const test::Finished finished =
        record({"sh", "-c", "rmdir " + folder + "; exec " CULKAN_FAKE_PROGRAM " threads"});
    CHECK_EQ(finished.exit_status, 5);
    CHECK_EQ(finished.output, "culkan-record: cannot write " + record.file + ": No such file or directory\n" +
                                  "100 calls\n100 calls\n100 calls\n100 calls\n");
}

TEST(if_the_disk_is_full_the_recording_ends_but_not_the_program) {
    // Here a file can only have 4096 bytes. The system would also send a signal, but the program ignores it.
    Record               record;
    const test::Finished finished =
        record({"sh", "-c", "trap '' XFSZ; ulimit -f 8; exec " CULKAN_FAKE_PROGRAM " threads"});
    CHECK_EQ(finished.exit_status, 5);
    CHECK_EQ(finished.output, "culkan-record: cannot write " + record.file + ": File too large\n" +
                                  "100 calls\n100 calls\n100 calls\n100 calls\n");
    CHECK_EQ(std::filesystem::file_size(record.file), 4096u);
}

TEST(a_program_that_closes_all_files_cannot_close_the_recording) {
    Record record;
    record({CULKAN_FAKE_PROGRAM, "close-everything"});
    CHECK_EQ(record.calls(0x29), 2);
}

TEST(the_recording_can_be_in_the_current_folder) {
    const test::TemporaryFolder folder;
    const std::string           record = CULKAN_RECORD_TOOL " -o recording.txt sh -c";
    test::run({"sh", "-c", "cd " + folder.path() + "; " + record + " 'cd /; " CULKAN_FAKE_PROGRAM " calls'"},
              {{"LD_PRELOAD", CULKAN_FAKE_DRIVER}});
    CHECK(std::filesystem::exists(folder.file("recording.txt")));
}

TEST(an_old_recording_is_replaced) {
    Record record;
    std::ofstream(record.file) << "something old\n";
    record({CULKAN_FAKE_PROGRAM, "calls"});
    CHECK_EQ(record.events().size(), 10u);
}

TEST(record_checks_its_command_line) {
    const auto run = [](std::vector<std::string> words) {
        words.insert(words.begin(), CULKAN_RECORD_TOOL);
        return test::run(words);
    };
    expect_contains(run({}).output, "culkan-record -o FILE");
    CHECK_EQ(run({"--help"}).exit_status, 0);
    CHECK_EQ(run({"true"}).output, "culkan-record: -o FILE is missing (see --help)\n");
    CHECK_EQ(run({"-o"}).output, "culkan-record: the file after -o is missing (see --help)\n");
    CHECK_EQ(run({"-x", "true"}).exit_status, 2);
    const Record record;
    CHECK_EQ(run({"-o", record.file}).output,
             "culkan-record: the program to start is missing (see --help)\n");
    expect_contains(run({"-o", "/no/such/folder/file", "true"}).output, "cannot write /no/such/folder/file");
    expect_contains(run({"-o", record.folder.path(), "true"}).output, "is not an ordinary file");
    CHECK_EQ(run({"-o", record.file, "no-such-program"}).exit_status, 127);
    CHECK(!record.exists());
}

// ---- The library that is loaded into the program ----

TEST(the_program_sees_nothing_but_the_functions_that_the_library_replaces) {
    std::istringstream symbols(test::run({NM, "-D", "--defined-only", CULKAN_RECORD_LIBRARY}).output);
    std::string        names;
    for (std::string address, type, name; symbols >> address >> type >> name;) names += name + " ";
    CHECK_EQ(names, "close ioctl ");
}

TEST(the_library_brings_its_own_cpp_runtime) {
    const std::string about = test::run({READELF, "-d", CULKAN_RECORD_LIBRARY}).output;
    expect_contains(about, "libc.so");
    for (const char *runtime : {"libstdc++", "libgcc_s"}) CHECK(!test::contains(about, runtime));
}

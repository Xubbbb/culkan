#include "platform/linux/caller.h"

#include "core/log.h"
#include "helpers.h"
#include "stand_in_driver.h"
#include "test.h"

#include <cstdint>
#include <dlfcn.h>
#include <link.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <vector>

using namespace culkan;
using test::contains;

namespace {

// Makes a call from one of the libraries that CMakeLists.txt builds, and returns who it was attributed to.
Caller caller_of(const std::string &library) {
    void *loaded = dlopen((std::string(CALLING_LIBRARIES) + "/" + library).c_str(), RTLD_NOW);
    if (!loaded) throw std::runtime_error(dlerror());
    auto *call_ioctl = reinterpret_cast<int (*)(int, unsigned long, void *)>(dlsym(loaded, "call_ioctl"));

    const test::Pipe pipe;
    int              bytes = -1;
    CHECK_EQ(call_ioctl(pipe.ends[0], FIONREAD, &bytes), 0);
    CHECK_EQ(bytes, 0);
    return test::driver().last_call.caller;
}

} // namespace

TEST(libraries_are_told_apart_by_their_file_names) {
    CHECK(caller_from_path("/usr/lib/x86_64-linux-gnu/libcuda.so.1") == Caller::Cuda);
    CHECK(caller_from_path("/usr/lib/x86_64-linux-gnu/libcuda.so.610.43.02") == Caller::Cuda);
    CHECK(caller_from_path("libcuda.so") == Caller::Cuda);

    CHECK(caller_from_path("/usr/lib/x86_64-linux-gnu/libnvidia-eglcore.so.610.43.02") == Caller::Graphics);
    CHECK(caller_from_path("/usr/lib/x86_64-linux-gnu/libnvidia-glcore.so.610.43.02") == Caller::Graphics);
    CHECK(caller_from_path("/usr/lib/x86_64-linux-gnu/libnvidia-glsi.so.610.43.02") == Caller::Graphics);
    CHECK(caller_from_path("/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0") == Caller::Graphics);
    CHECK(caller_from_path("/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0") == Caller::Graphics);

    CHECK(caller_from_path("/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1") == Caller::Other);
    CHECK(caller_from_path("/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.610.43.02") == Caller::Other);
    CHECK(caller_from_path("/usr/lib/x86_64-linux-gnu/libnvidia-opencl.so.610.43.02") == Caller::Other);
    CHECK(caller_from_path("/usr/lib/x86_64-linux-gnu/libnvidia-encode.so.1") == Caller::Other);
    CHECK(caller_from_path("/usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.1") == Caller::Other);
    CHECK(caller_from_path("/usr/lib/x86_64-linux-gnu/libc.so.6") == Caller::Other);
    CHECK(caller_from_path("/usr/local/cuda/lib64/libcudart.so.13") == Caller::Other);
    CHECK(caller_from_path("/usr/lib/x86_64-linux-gnu/libcudadebugger.so.1") == Caller::Other);
    CHECK(caller_from_path("/usr/lib/aarch64-linux-gnu/nvidia/libnvrm_gpu.so") == Caller::Other);
    CHECK(caller_from_path("/opt/libcuda.so.1/libtracer.so") == Caller::Other);
    CHECK(caller_from_path("") == Caller::Other);
}

TEST(the_library_that_contains_an_address_is_found) {
    CHECK(contains(library_at(dlsym(RTLD_DEFAULT, "getenv")), "/libc.so"));
    CHECK_EQ(std::string(library_at(reinterpret_cast<const void *>(&caller_of))), ""); // the program itself

    int         on_the_stack = 0;
    const auto *last_byte    = reinterpret_cast<const void *>(UINTPTR_MAX);
    CHECK_EQ(std::string(library_at(&on_the_stack)), "");
    CHECK_EQ(std::string(library_at(nullptr)), "");
    CHECK_EQ(std::string(library_at(last_byte)), "");
}

TEST(a_call_belongs_to_the_library_that_makes_it) {
    CHECK(caller_of("libcuda.so.0") == Caller::Cuda);
    CHECK(caller_of("libnvidia-eglcore.so.0") == Caller::Graphics);
    CHECK(caller_of("libGLX_nvidia.so.0") == Caller::Graphics);
    CHECK(caller_of("libnvidia-ml.so.0") == Caller::Other);
    CHECK(caller_of("libtracer.so") == Caller::Other);
    CHECK(caller_of("libcuda.so.0") == Caller::Cuda); // now from memory

    const test::Pipe pipe;
    test::bytes_in(pipe);
    CHECK(test::driver().last_call.caller == Caller::Other); // the program itself
}

// A program can generate code, so there is no limit to the number of places that make calls.
TEST(answers_stay_right_when_calls_come_from_very_many_places) {
    void       *library = dlopen(CALLING_LIBRARIES "/libcuda.so.0", RTLD_NOW);
    const auto *cuda    = static_cast<const char *>(dlsym(library, "call_ioctl"));
    void       *memory  = mmap(nullptr, 1 << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    const auto *generated = static_cast<const char *>(memory);

    std::vector<std::thread> threads;
    for (int t = 0; t < 4; t++)
        threads.emplace_back([&] {
            for (int i = 0; i < 5000; i++) {
                CHECK(caller_at(generated + i) == Caller::Other);
                CHECK(caller_at(cuda + i % 8) == Caller::Cuda);
            }
        });
    for (std::thread &thread : threads) thread.join();
    munmap(memory, 1 << 20);
}

// This would hang if the search for the caller took the lock of the dynamic linker.
TEST_IN_CHILD(a_library_can_wait_for_a_thread_that_makes_calls_while_it_is_loaded) {
    void *library = dlopen(CALLING_LIBRARIES "/libwaits.so", RTLD_NOW);
    REQUIRE(library != nullptr);
    REQUIRE(*static_cast<int *>(dlsym(library, "bytes_in_pipe")) == 4);
    return true;
}

#if __GLIBC_PREREQ(2, 35)
TEST(a_forked_child_can_find_callers_even_if_a_thread_was_searching_during_the_fork) {
    void                    *library   = dlopen(CALLING_LIBRARIES "/libcuda.so.0", RTLD_NOW);
    static std::atomic<bool> searching = false, done = false;
    std::thread              thread([] {
        dl_iterate_phdr(
            [](dl_phdr_info *, size_t, void *) {
                searching = true;
                while (!done) usleep(1000);
                return 1;
            },
            nullptr);
    });
    while (!searching) usleep(1000);
    CHECK(test::in_child([library] {
        const auto *new_address = static_cast<const char *>(dlsym(library, "call_close")) + 1;
        return caller_at(new_address) == Caller::Cuda;
    }));
    done = true;
    thread.join();
}
#endif

TEST(a_tracer_that_calls_the_driver_is_mentioned_once) {
    const auto log = [](const char *library, const char *file) {
        return test::log_of(LogLevel::Info, [=] { mention_caller(library, file); });
    };
    const char tracer[] = "/opt/libtracer.so", other[] = "/opt/libother.so", program[] = "";
    CHECK_EQ(log(tracer, "/dev/pts/3"), "");
    CHECK_EQ(log(tracer, "/dev/nvme0n1"), "");
    CHECK(contains(log(tracer, "/dev/nvidiactl"), "/opt/libtracer.so"));
    CHECK_EQ(log(tracer, "/dev/nvidia0"), "");
    CHECK(contains(log(other, "/dev/nvidia-uvm"), "/opt/libother.so"));
    CHECK(contains(log(program, "/dev/nvidia0"), "the program itself"));

    // There is room for 16 libraries. The rest is not worth a mention.
    const std::vector<std::string> many(100, "/opt/another.so");
    int                            mentioned = 0;
    for (const std::string &library : many) mentioned += !log(library.c_str(), "/dev/nvidia0").empty();
    CHECK_EQ(mentioned, 13);
}

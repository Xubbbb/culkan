// Culkan's hooks are part of this test program, so ioctl() and close() are the hooks here, just as they
// are in a program that has loaded libculkan.so.
#include "core/session.h"
#include "helpers.h"
#include "ipc/client.h"
#include "stand_in_driver.h"
#include "test.h"

#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <functional>
#include <new>
#include <pthread.h>
#include <string>
#include <thread>
#include <vector>

using namespace culkan;
using test::bytes_in;
using test::driver;
using test::is_open;
using test::Pipe;

namespace {

// What a library does while it loads, before Culkan's start code runs.
struct EarlyCalls {
    bool before_culkan;
    int  bytes, closed;
} g_early;

[[gnu::constructor(101)]] void make_early_calls() {
    int ends[2];
    if (pipe(ends) != 0 || write(ends[1], "abc", 3) != 3) return;
    ioctl(ends[0], FIONREAD, &g_early.bytes);
    g_early.closed        = close(ends[0]) + close(ends[1]);
    g_early.before_culkan = !test::culkan_has_started();
}

int threads_of_this_process() {
    int found = 0;
    for ([[maybe_unused]] const auto &thread : std::filesystem::directory_iterator("/proc/self/task")) found++;
    return found;
}

// Must this thread not allocate memory now?
constinit thread_local bool t_allocator_is_locked = false;

} // namespace

// If these were inlined, the compiler would see that new and free() do not belong together, and warn.
[[gnu::noinline]] void *operator new(size_t size) {
    if (t_allocator_is_locked) abort(); // The real one would wait forever.
    void *memory = std::malloc(size);
    if (!memory) throw std::bad_alloc();
    return memory;
}
[[gnu::noinline]] void operator delete(void *memory) noexcept { std::free(memory); }
[[gnu::noinline]] void operator delete(void *memory, size_t) noexcept { std::free(memory); }

TEST(calls_work_before_culkan_has_started) {
    CHECK(g_early.before_culkan);
    CHECK_EQ(g_early.bytes, 3);
    CHECK_EQ(g_early.closed, 0);
}

TEST(the_backend_sees_every_ioctl_with_its_arguments) {
    const Pipe pipe;
    const int  calls = driver().calls;
    int        bytes = -1;
    CHECK_EQ(ioctl(pipe.ends[0], FIONREAD, &bytes), 0);
    CHECK_EQ(driver().calls.load(), calls + 1);
    CHECK_EQ(driver().last_call.file, pipe.ends[0]);
    CHECK_EQ(driver().last_call.request, static_cast<unsigned long>(FIONREAD));
    CHECK_EQ(driver().last_call.arguments, static_cast<void *>(&bytes));
}

TEST(the_backend_hears_of_a_file_before_it_is_closed) {
    const int file = open("/dev/null", O_RDONLY);
    CHECK_EQ(close(file), 0);
    CHECK_EQ(driver().last_closed, file);
    CHECK(driver().last_closed_was_open);
    CHECK(!is_open(file));
}

TEST(errno_is_what_the_real_call_left) {
    const Pipe pipe;
    errno = ENOENT;
    CHECK_EQ(bytes_in(pipe), 0);
    CHECK_EQ(errno, ENOENT);
    CHECK_EQ(close(dup(pipe.ends[0])), 0);
    CHECK_EQ(errno, ENOENT);

    CHECK_EQ(ioctl(pipe.ends[0], TIOCGWINSZ, nullptr), -1);
    CHECK_EQ(errno, ENOTTY);
    CHECK_EQ(close(-1), -1);
    CHECK_EQ(errno, EBADF);
}

// The backend can be busy with a call, or with a new setting.
TEST_IN_CHILD(a_signal_handler_can_make_calls_while_the_backend_is_busy) {
    static int file;
    std::signal(SIGUSR1, [](int) {
        int bytes;
        ioctl(file, FIONREAD, &bytes);
        close(file);
    });
    const Pipe pipe;

    const std::vector<std::function<void()>> reasons = {[&] { bytes_in(pipe); }, [] { culkan_set_quota(20); }};
    for (const auto &make_busy : reasons) {
        file                = open("/dev/null", O_RDONLY);
        driver().while_busy = [] { raise(SIGUSR1); };
        make_busy();
        driver().while_busy = nullptr;
        REQUIRE(!is_open(file));
        REQUIRE(bytes_in(pipe) == 0);
    }
    return true;
}

// Python does this whenever it starts another program: the child uses the memory of its parent, and
// closes all files that the other program must not see.
TEST(a_vfork_child_that_closes_its_files_does_not_confuse_the_backend) {
    const Pipe pipe;
    const int  calls = driver().calls, closes = driver().closes;
    const auto run_child = [&pipe]() -> pid_t {
        const pid_t child = vfork();
        if (child == 0) {
            ioctl(pipe.ends[0], FIOCLEX);
            close(pipe.ends[0]);
            close(pipe.ends[1]);
            _exit(0);
        }
        return child;
    };
    CHECK_EQ(test::status_of(run_child()), 0);
    CHECK_EQ(driver().calls.load(), calls);
    CHECK_EQ(driver().closes.load(), closes);
    CHECK(is_open(pipe.ends[0]));

    bytes_in(pipe);
    CHECK_EQ(driver().calls.load(), calls + 1); // The backend still sees what the parent does.
}

TEST(a_forked_child_starts_over) {
    const Session *parents_session = &session();
    const Driver  *parents_driver  = session().driver();
    CHECK(test::in_child([=] {
        const Pipe pipe;
        REQUIRE(bytes_in(pipe) == 0);
        REQUIRE(&session() != parents_session);
        REQUIRE(session().driver() != parents_driver);
        REQUIRE(driver().calls == 1);
        return true;
    }));
    CHECK(session().driver() == parents_driver);
}

TEST(a_forked_child_only_starts_over_when_it_makes_a_call) {
    CHECK(test::in_child([] {
        const Pipe pipe;
        REQUIRE(close(dup(pipe.ends[0])) == 0);
        REQUIRE(!session_exists());
        REQUIRE(bytes_in(pipe) == 0);
        REQUIRE(session_exists());
        return true;
    }));
}

// Some memory allocators are locked during a fork(). If they have registered for it later than Culkan, they
// are still locked when Culkan's handler runs in the child.
TEST(a_child_can_start_over_while_the_memory_allocator_is_locked) {
    const auto lock   = [] { t_allocator_is_locked = true; };
    const auto unlock = [] { t_allocator_is_locked = false; };
    CHECK_EQ(pthread_atfork(lock, unlock, unlock), 0);
    CHECK(test::in_child([] {
        const Pipe pipe;
        REQUIRE(bytes_in(pipe) == 0);
        REQUIRE(driver().calls == 1);
        return true;
    }));
}

TEST(a_forked_child_can_fork_again) {
    CHECK(test::in_child([] {
        return test::in_child([] {
            const Pipe pipe;
            REQUIRE(bytes_in(pipe) == 0);
            REQUIRE(driver().calls == 1);
            return true;
        });
    }));
}

TEST(a_forked_child_does_not_wait_for_locks_that_threads_of_its_parent_hold) {
    std::atomic<bool>        done = false;
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; t++)
        threads.emplace_back([&] {
            while (!done) {
                const Pipe pipe;
                bytes_in(pipe);
                culkan_status_t status;
                session().status(0, &status);
            }
        });
    for (int i = 0; i < 30; i++)
        CHECK(test::in_child([] {
            const Pipe      pipe;
            culkan_status_t status;
            REQUIRE(bytes_in(pipe) == 0);
            REQUIRE(session().status(0, &status) == 0);
            REQUIRE(session().set_quota(20) == 20);
            return true;
        }));
    done = true;
    for (std::thread &thread : threads) thread.join();
}

// The child of a fork() reads its settings anew, so these tests can use one instead of another program.
TEST(a_quota_is_announced_to_the_backend_at_the_start) {
    CHECK(test::in_child([] { return driver().partition_changes == 0; }));
    setenv("CULKAN_QUOTA", "20", 1);
    CHECK(test::in_child([] { return driver().partition_changes == 1; }));
    unsetenv("CULKAN_QUOTA");
}

TEST(a_child_does_not_repeat_that_a_setting_makes_no_sense) {
    setenv("CULKAN_QUOTA", "many", 1);
    setenv("CULKAN_LOG", "error", 1);
    CHECK(test::in_child([] {
        const Pipe pipe;
        return test::log_of(LogLevel::Error, [&] { bytes_in(pipe); }).empty();
    }));
    setenv("CULKAN_LOG", "off", 1);
    unsetenv("CULKAN_QUOTA");
}

TEST(the_control_socket_is_opened_when_the_program_uses_a_gpu) {
    const std::string path = "/tmp/culkan-test-" + std::to_string(getpid()) + ".socket";
    setenv("CULKAN_SOCKET", path.c_str(), 1);
    CHECK(test::in_child([&] {
        const Pipe pipe;
        const int  threads = threads_of_this_process();
        bytes_in(pipe);
        REQUIRE(!std::filesystem::exists(path));
        REQUIRE(threads_of_this_process() == threads);

        errno = ENOENT;
        REQUIRE(ioctl(pipe.ends[0], test::kUseGpu, nullptr) == 0);
        REQUIRE(errno == ENOENT);
        REQUIRE(std::filesystem::exists(path));
        REQUIRE(threads_of_this_process() == threads + 1);
        REQUIRE(ask(path, "status 0").value_or(Reply{})["chip"] == "AD102");

        // The next call does not try it again.
        REQUIRE(test::log_of(LogLevel::Error, [&] { bytes_in(pipe); }).empty());
        return true;
    }));
    unlink(path.c_str());
    unsetenv("CULKAN_SOCKET");
}

TEST_IN_CHILD(without_the_setting_there_is_no_control_socket) {
    const Pipe pipe;
    const int  threads = threads_of_this_process();
    ioctl(pipe.ends[0], test::kUseGpu, nullptr);
    REQUIRE(session().uses_gpu());
    REQUIRE(threads_of_this_process() == threads);
    return true;
}

TEST(several_threads_can_make_calls_at_once) {
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; t++)
        threads.emplace_back([t] {
            for (int i = 0; i < 1000; i++) {
                const Pipe pipe;
                CHECK_EQ(write(pipe.ends[1], "12345678", static_cast<size_t>(t)), t);
                CHECK_EQ(bytes_in(pipe), t);
            }
        });
    for (std::thread &thread : threads) thread.join();
}

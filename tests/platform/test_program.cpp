// A program that does what many programs do with ioctl() and close(). CMakeLists.txt runs it without
// Culkan and with it, and the program must not be able to tell the difference.
#include "helpers.h"
#include "run_program.h"
#include "stand_in_driver.h"
#include "test.h"

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <pthread.h>
#include <spawn.h>
#include <termios.h>
#include <thread>
#include <unistd.h>
#include <vector>

using test::bytes_in;
using test::is_open;
using test::Pipe;

TEST(a_new_program_has_nothing_in_it_that_it_did_not_ask_for) {
    CHECK_EQ(test::run({LOOK_AROUND}).output, test::run({"env", "-u", "LD_PRELOAD", LOOK_AROUND}).output);
}

TEST(ioctl_answers_through_a_pointer) {
    const Pipe pipe;
    CHECK_EQ(bytes_in(pipe), 0);
    CHECK_EQ(write(pipe.ends[1], "12345", 5), 5);
    CHECK_EQ(bytes_in(pipe), 5);
}

TEST(ioctl_works_without_an_argument) {
    const int file = open("/dev/null", O_RDONLY);
    CHECK_EQ(ioctl(file, FIOCLEX), 0);
    CHECK_EQ(fcntl(file, F_GETFD), FD_CLOEXEC);
    CHECK_EQ(ioctl(file, FIONCLEX), 0);
    CHECK_EQ(fcntl(file, F_GETFD), 0);
    close(file);
}

TEST(ioctl_takes_a_number_and_returns_one) {
    const int terminal = posix_openpt(O_RDWR | O_NOCTTY);
    int       unlock   = 0;
    CHECK_EQ(ioctl(terminal, TIOCSPTLCK, &unlock), 0);
    const int other_end = ioctl(terminal, TIOCGPTPEER, O_RDWR | O_NOCTTY); // opens a file
    CHECK(other_end > terminal);
    winsize size{.ws_row = 24, .ws_col = 80, .ws_xpixel = 0, .ws_ypixel = 0};
    CHECK_EQ(ioctl(terminal, TIOCSWINSZ, &size), 0);
    size = {};
    CHECK_EQ(ioctl(other_end, TIOCGWINSZ, &size), 0);
    CHECK_EQ(size.ws_col, 80);
    CHECK_EQ(ioctl(other_end, TCFLSH, TCIFLUSH), 0);
    close(other_end);
    close(terminal);
}

TEST(ioctl_reports_errors) {
    const Pipe pipe;
    int        bytes = 0;
    CHECK_EQ(ioctl(-1, FIONREAD, &bytes), -1);
    CHECK_EQ(errno, EBADF);
    CHECK_EQ(ioctl(pipe.ends[0], TIOCGWINSZ, &bytes), -1);
    CHECK_EQ(errno, ENOTTY);
    CHECK_EQ(ioctl(pipe.ends[0], FIONREAD, nullptr), -1);
    CHECK_EQ(errno, EFAULT);
}

TEST(close_closes_a_file_once) {
    const int file = open("/dev/null", O_RDONLY);
    CHECK_EQ(close(file), 0);
    CHECK(!is_open(file));
    CHECK_EQ(close(file), -1);
    CHECK_EQ(errno, EBADF);
    CHECK_EQ(close(-1), -1);
    CHECK_EQ(errno, EBADF);
}

TEST(calls_that_succeed_leave_errno_alone) {
    const Pipe pipe;
    errno = ENOENT;
    bytes_in(pipe);
    CHECK_EQ(close(dup(pipe.ends[0])), 0);
    CHECK_EQ(errno, ENOENT);
}

TEST(threads_do_not_disturb_each_other) {
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; t++)
        threads.emplace_back([t] {
            for (int i = 0; i < 500; i++) {
                const Pipe pipe;
                CHECK_EQ(write(pipe.ends[1], "12345678", static_cast<size_t>(t)), t);
                CHECK_EQ(bytes_in(pipe), t);
                CHECK_EQ(ioctl(-1, FIONREAD, nullptr), -1);
                CHECK_EQ(errno, EBADF);
            }
        });
    for (std::thread &thread : threads) thread.join();
}

TEST(a_forked_child_can_make_calls) {
    const Pipe pipe;
    CHECK(test::in_child([&] {
        REQUIRE(write(pipe.ends[1], "12", 2) == 2);
        REQUIRE(bytes_in(pipe) == 2);
        REQUIRE(close(pipe.ends[0]) == 0);
        REQUIRE(!is_open(pipe.ends[0]));
        return true;
    }));
    CHECK_EQ(bytes_in(pipe), 2);
}

TEST(a_process_with_busy_threads_can_be_forked) {
    std::atomic<bool>        done = false;
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; t++)
        threads.emplace_back([&] {
            while (!done) {
                const Pipe pipe;
                bytes_in(pipe);
            }
        });
    for (int i = 0; i < 30; i++)
        CHECK(test::in_child([] {
            const Pipe pipe;
            return bytes_in(pipe) == 0;
        }));
    done = true;
    for (std::thread &thread : threads) thread.join();
}

TEST(a_child_can_start_another_program) {
    const auto start = [](pid_t child) {
        if (child == 0) execl("/proc/self/exe", "a program", "ioctl_reports_errors", nullptr);
        return child;
    };
    std::cout.flush();
    CHECK_EQ(test::status_of(start(fork())), 0);

    pid_t child = -1;
    char *arguments[] = {const_cast<char *>("a program"), const_cast<char *>("ioctl_reports_errors"), nullptr};
    CHECK_EQ(posix_spawn(&child, "/proc/self/exe", nullptr, nullptr, arguments, environ), 0);
    CHECK_EQ(test::status_of(child), 0);
}

TEST(a_signal_handler_can_make_calls) {
    static int  file;
    static Pipe pipe;
    file = open("/dev/null", O_RDONLY);
    std::signal(SIGUSR1, [](int) {
        const int old_errno = errno;
        bytes_in(pipe);
        close(file);
        errno = old_errno;
    });
    raise(SIGUSR1);
    std::signal(SIGUSR1, SIG_DFL);
    CHECK(!is_open(file));
}

// A cancelled thread ends in the next function that waits for something. close() counts as one, but ioctl()
// does not.
TEST(a_cancelled_thread_ends_in_close_but_not_in_ioctl) {
    static Pipe pipe;
    static bool still_there = false;
    pthread_t   thread;
    void       *result = nullptr;
    pthread_create(
        &thread, nullptr,
        [](void *) -> void * {
            pthread_cancel(pthread_self());
            bytes_in(pipe);
            still_there = true;
            close(pipe.ends[0]);
            return nullptr;
        },
        nullptr);
    pthread_join(thread, &result);
    CHECK(still_there);
    CHECK_EQ(result, PTHREAD_CANCELED);
}

// This is how some programs stop a thread that waits in ioctl().
TEST(a_thread_that_can_be_cancelled_at_any_moment_ends_right_after_a_call) {
    static Pipe pipe;
    static bool still_there = false;
    pthread_t   thread;
    void       *result = nullptr;
    pthread_create(
        &thread, nullptr,
        [](void *) -> void * {
            pthread_setcanceltype(PTHREAD_CANCEL_ASYNCHRONOUS, nullptr);
            ioctl(pipe.ends[0], test::kCancel, nullptr); // Only the stand-in for the backend knows this one.
            pthread_cancel(pthread_self());
            still_there = true;
            return nullptr;
        },
        nullptr);
    pthread_join(thread, &result);
    CHECK(!still_there);
    CHECK_EQ(result, PTHREAD_CANCELED);
}

#ifndef __SANITIZE_THREAD__ // It adds code to every function that does not allow this.
TEST(such_a_thread_can_also_end_between_any_two_instructions_of_a_hook) {
    static Pipe              pipe;
    static std::atomic<bool> started;
    const int                next_file = dup(pipe.ends[0]); // the number that the next file will get
    close(next_file);
    for (int i = 0; i < 3000; i++) {
        pthread_t thread;
        void     *result = nullptr;
        started          = false;
        pthread_create(
            &thread, nullptr,
            [](void *) -> void * {
                pthread_setcanceltype(PTHREAD_CANCEL_ASYNCHRONOUS, nullptr);
                started = true;
                for (int bytes;;) {
                    ioctl(pipe.ends[0], FIONREAD, &bytes);
                    close(-1);
                }
            },
            nullptr);
        while (!started) std::this_thread::yield();
        pthread_cancel(thread);
        pthread_join(thread, &result);
        CHECK_EQ(result, PTHREAD_CANCELED);
        // The backend's stand-in opens a file in each call. It stays open if glibc ends the thread there, see
        // forbid_cancellation().
        if (is_open(next_file)) close(next_file);
    }
}
#endif

// Some programs do this to get a thread out of a call that does not return.
TEST(a_signal_handler_can_end_the_thread_that_it_interrupts) {
    static Pipe pipe;
    std::signal(SIGUSR1, [](int) { pthread_exit(&pipe); });
    pthread_t thread;
    void     *result = nullptr;
    pthread_create(
        &thread, nullptr,
        [](void *) -> void * {
            ioctl(pipe.ends[0], test::kInterrupt, nullptr); // only interrupts the stand-in for the backend
            raise(SIGUSR1);
            return nullptr;
        },
        nullptr);
    pthread_join(thread, &result);
    std::signal(SIGUSR1, SIG_DFL);
    CHECK_EQ(result, static_cast<void *>(&pipe));
    CHECK_EQ(bytes_in(pipe), 0);
}

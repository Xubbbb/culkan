// What several tests of the platform code and of the control socket need.
#pragma once

#include "log_capture.h"
#include "test.h"

#include <fcntl.h>
#include <functional>
#include <iostream>
#include <string>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>

namespace test {

inline bool is_open(int file) { return fcntl(file, F_GETFD) != -1; }

struct Pipe {
    Pipe() { CHECK_EQ(pipe(ends), 0); }
    ~Pipe() {
        close(ends[0]);
        close(ends[1]);
    }
    int ends[2];
};

// Makes a call that works with any pipe, and returns its answer.
inline int bytes_in(const Pipe &pipe) {
    int bytes = -1;
    CHECK_EQ(ioctl(pipe.ends[0], FIONREAD, &bytes), 0);
    return bytes;
}

// Waits until a child has ended. Returns its exit status, or -1 if a signal has ended it.
inline int status_of(pid_t child) {
    int status = 0;
    if (waitpid(child, &status, 0) != child || !WIFEXITED(status)) return -1;
    return WEXITSTATUS(status);
}

// Runs `body` in the child of a fork(). Returns true if `body` does and if no CHECK() has failed there. If
// the child crashes or hangs, this returns false.
inline bool in_child(const std::function<bool()> &body) {
    std::cout.flush();
    const pid_t child = fork();
    if (child == 0) {
        alarm(20);
        // An exception must end the child here. Otherwise the child would go on with the next test.
        const bool passed = [&]() noexcept { return body() && !has_failed(); }();
        std::cout.flush();
        _exit(passed ? 0 : 1);
    }
    return status_of(child) == 0;
}

// Returns what `body` writes to the log at this level.
inline std::string log_of(culkan::LogLevel level, const std::function<void()> &body) {
    const LogCapture log(level);
    body();
    return log.text();
}

} // namespace test

// A test that runs in a process of its own and ends with `return true`.
#define TEST_IN_CHILD(name)                                \
    static bool name##_in_child();                         \
    TEST(name) { CHECK(test::in_child(name##_in_child)); } \
    static bool name##_in_child()

// Ends the body of such a test, or of in_child(), if the condition is not true.
#define REQUIRE(condition)                                                                             \
    do {                                                                                               \
        if (condition) break;                                                                          \
        std::cout << __FILE__ << ":" << __LINE__ << ": not true in a child process: " #condition "\n"; \
        return false;                                                                                  \
    } while (false)

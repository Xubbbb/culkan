// Takes the place of the backends in these tests. It passes every call on, as the real ones do with most
// calls, and remembers what it has seen. It also does what a backend may do and hooks have to cope with:
// it holds a lock while it works, it opens files, and it leaves another errno behind when a call has
// succeeded.
#pragma once

#include "core/session.h"
#include "platform/platform.h"

#include <atomic>
#include <csignal>
#include <functional>
#include <mutex>

namespace test {

// The kernel does not know calls with these numbers. With the first, a program uses a GPU from then on.
// While the backend works on the second, it is interrupted by the signal SIGUSR1. While it works on the
// third, its thread is cancelled.
constexpr unsigned long kUseGpu    = 0xc0de0001;
constexpr unsigned long kInterrupt = 0xc0de0002;
constexpr unsigned long kCancel    = 0xc0de0003;

class StandInDriver : public culkan::Driver {
public:
    StandInDriver(culkan::Session &session, culkan::Platform &platform);

    int             on_call(const culkan::DriverCall &call) override;
    void            on_close(int file) override;
    void            partition_changed() override;
    PartitionStatus partition_status(const culkan::Gpu &) override {
        return {CULKAN_ACTIVE, CULKAN_NO_REASON};
    }

    std::atomic<int> calls             = 0;
    std::atomic<int> closes            = 0;
    std::atomic<int> partition_changes = 0;

    // The most recent ones, for tests that only use one thread.
    culkan::DriverCall last_call{};
    int                last_closed          = -1;
    bool               last_closed_was_open = false;

    // Runs while the driver holds its lock.
    std::function<void()> while_busy;

private:
    // The compiler knows that raise() throws nothing, so it would not release the lock if raise() were
    // called directly and the thread ended there. For functions that wait in the kernel, it does.
    const std::function<void()> interrupt_ = [] { raise(SIGUSR1); };

    culkan::Session  &session_;
    culkan::Platform &platform_;
    std::mutex        mutex_;
};

// The one that this process uses. A forked child has another one than its parent.
StandInDriver &driver();

// Has Culkan's start code run?
bool culkan_has_started();

} // namespace test

#include "stand_in_driver.h"

#include "drivers/drivers.h"

#include <cerrno>
#include <fcntl.h>
#include <pthread.h>

namespace test {
namespace {

constinit bool g_started = false;

} // namespace

StandInDriver::StandInDriver(culkan::Session &session, culkan::Platform &platform)
    : session_(session), platform_(platform) {
    // A backend may open files at this point.
    platform.close_device(platform.open_device("/dev/null"));
}

int StandInDriver::on_call(const culkan::DriverCall &call) {
    {
        std::lock_guard lock(mutex_);
        calls++;
        last_call = call;
        if (while_busy) while_busy();
        platform_.close_device(platform_.open_device("/dev/null"));
        if (call.request == kInterrupt) interrupt_();
        if (call.request == kCancel) pthread_cancel(pthread_self());
    }
    if (call.request == kUseGpu) {
        session_.add_gpu({culkan::find_chip(0x190, 0x2), {64, 11}, "0000:01:00.0"});
        return 0;
    }
    const int result = platform_.driver_call(call.file, call.request, call.arguments);
    if (result != -1) errno = EXDEV;
    return result;
}

void StandInDriver::on_close(int file) {
    std::lock_guard lock(mutex_);
    closes++;
    last_closed          = file;
    last_closed_was_open = fcntl(file, F_GETFD) != -1;
    errno                = EXDEV;
}

void StandInDriver::partition_changed() {
    std::lock_guard lock(mutex_);
    partition_changes++;
    if (while_busy) while_busy();
}

StandInDriver &driver() { return static_cast<StandInDriver &>(*culkan::session().driver()); }

bool culkan_has_started() { return g_started; }

} // namespace test

std::unique_ptr<culkan::Driver> culkan::make_driver(Session &session, Platform &platform) {
    test::g_started = true;
    return std::make_unique<test::StandInDriver>(session, platform);
}

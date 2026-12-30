// A call that CUDA or Vulkan makes into the kernel driver, from when it arrives until it returns.
#pragma once

#include "core/driver.h"
#include "drivers/rm/structures.h"
#include "platform/platform.h"

#include <cerrno>
#include <sys/ioctl.h>

namespace culkan::rm {

class ProgramCall {
public:
    ProgramCall(const DriverCall &call, Platform &platform)
        : caller(call.caller), file(call.file), original_(call), platform_(platform) {
        if (!is_to_rm()) return;
        number_    = _IOC_NR(call.request);
        size_      = _IOC_SIZE(call.request);
        arguments_ = call.arguments;
        if (const auto *wrapped = rm_arguments<WrappedArgs>()) {
            number_    = wrapped->number;
            size_      = wrapped->size;
            arguments_ = wrapped->arguments;
        }
    }

    // If the call has failed, errno says why. This leaves there what the driver has left, no matter which
    // calls Culkan has made after that.
    ~ProgramCall() { errno = error_; }

    ProgramCall(const ProgramCall &)            = delete;
    ProgramCall &operator=(const ProgramCall &) = delete;

    const Caller caller;
    const int    file;

    bool is_to_rm() const { return _IOC_TYPE(original_.request) == 'F'; }

    // The arguments, if this is that call to RM. Null if it is another one, or if there are none or
    // fewer than expected.
    template <typename Args> Args *rm_arguments() const {
        const bool is_it = number_ == Args::kNumber && size_ >= sizeof(Args);
        return is_it ? static_cast<Args *>(arguments_) : nullptr;
    }

    // The same for a call to nvidia-uvm. These do not say how large their arguments are.
    template <typename Args> Args *uvm_arguments() const {
        const bool is_it = original_.request == Args::kRequest && original_.arguments &&
                           platform_.path_of(file) == kUvmPath;
        return is_it ? static_cast<Args *>(original_.arguments) : nullptr;
    }

    // Lets the driver handle the call, and returns what ioctl() returns. After a second attempt, only
    // that one counts.
    int pass_on() {
        const int result = platform_.driver_call(file, original_.request, original_.arguments);
        error_           = errno;
        return result;
    }

private:
    const DriverCall &original_;
    Platform         &platform_;
    int               error_ = 0;

    // Only for calls to RM.
    unsigned number_    = 0;
    size_t   size_      = 0;
    void    *arguments_ = nullptr;
};

} // namespace culkan::rm

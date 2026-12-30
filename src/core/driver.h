// What Culkan needs from the backend for one kernel driver. There is one for desktop and server GPUs
// (drivers/rm) and one for Jetson (drivers/nvgpu).
#pragma once

#include "culkan/culkan.h"

namespace culkan {

struct Gpu;

// The library that makes a call into the kernel driver. On Jetson, CUDA and Vulkan both make their
// calls through one library, which counts as Other. The backend has to tell them apart by itself.
enum class Caller { Cuda, Graphics, Other };

// One such call, with the arguments of ioctl().
struct DriverCall {
    Caller        caller;
    int           file;      // the open device file
    unsigned long request;   // which call it is, and how large its parameters are
    void         *arguments; // in the caller's memory
};

class Driver {
public:
    virtual ~Driver() = default;

    // Handles a call from CUDA or the graphics driver, and returns what that library gets back. The
    // backend passes most calls on as they are. For the others it can change the arguments, answer
    // the call itself, or make further calls of its own. It must put changed arguments back before
    // it returns, because the caller may look at them again.
    //
    // If this returns -1, errno has to say why, as after ioctl(). In all other cases, the platform code
    // looks after the program's errno.
    //
    // Several threads can call this at the same time.
    virtual int on_call(const DriverCall &call) = 0;

    // The program is about to close a file, which also frees everything that was created through it.
    // Programs close many files, and few of them belong to a kernel driver. For the others, this must
    // return without waiting for a lock. A signal handler can close a file, too, and it may have
    // interrupted a thread that holds the lock.
    virtual void on_close(int file) = 0;

    // The partition's setting has changed: sends the new one to every GPU, without waiting for them.
    // The first call switches partitioning on. It can come at any time, even while the program is
    // already rendering.
    virtual void partition_changed() = 0;

    // Has this GPU carried out the current setting? Sending the same one again does not change the
    // answer.
    struct PartitionStatus {
        culkan_state_t  state; // waiting, active or inactive
        culkan_reason_t reason;
    };
    virtual PartitionStatus partition_status(const Gpu &gpu) = 0;
};

} // namespace culkan

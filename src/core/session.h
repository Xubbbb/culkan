// Everything Culkan knows about this process: the settings, the GPUs in use, and the driver backend.
#pragma once

#include "core/config.h"
#include "core/driver.h"
#include "core/gpu.h"
#include "core/partition.h"
#include "culkan/culkan.h"

#include <deque>
#include <memory>
#include <mutex>

namespace culkan {

class Session {
public:
    explicit Session(const Config &settings);

    const Config config;
    Partition    partition;

    // ---- For the platform code ----

    // The backend for this machine's kernel driver. It has to be set before other threads use the session.
    // If partitioning is on already, this tells the backend.
    void    set_driver(std::unique_ptr<Driver> driver);
    Driver *driver() const { return driver_.get(); }

    // Does the program use a GPU yet?
    bool uses_gpu() const;

    // ---- For the driver backend ----

    // The backend calls this when the program starts to use a GPU. docs/architecture.md says when that is
    // ("Several GPUs"). The reference stays valid.
    Gpu &add_gpu(const GpuInfo &info);

    // ---- For the C API and the control socket. The functions do what culkan.h says. ----

    int set_mode(culkan_mode_t mode);
    int set_quota(unsigned tpcs);
    int set_cap(culkan_cap_t cap);
    int balanced_quota(unsigned tpcs) const;
    int status(unsigned index, culkan_status_t *out) const;

private:
    void       tell_driver(); // that the partition has changed
    const Gpu *gpu(size_t index) const;

    std::unique_ptr<Driver> driver_;
    mutable std::mutex      mutex_; // protects the list below, but not the GPUs in it
    std::deque<Gpu>         gpus_;
};

// The session of this process. It starts when somebody first asks for it, which can be before the library's
// own start code has run. It is never destroyed, because CUDA and Vulkan still make driver calls while the
// process exits.
Session &session();

// Has it started?
bool session_exists();

// Creates the driver for the session of this process. The code for each platform defines this function.
// In a program without such code, the session has no driver.
std::unique_ptr<Driver> make_driver_for(Session &session);

// Forgets the session, so that a new one starts when it is needed. This is for the child of a fork(), which
// can use nothing from its parent's session: another thread may have held one of its locks. It takes no
// lock and allocates no memory, because the program's memory allocator may not be ready at that moment.
void forget_session();

} // namespace culkan

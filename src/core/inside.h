// Marks the threads that are in one of Culkan's own functions.
#pragma once

namespace culkan {

inline constinit thread_local bool t_inside_culkan = false;

// A thread is inside Culkan as long as this lives.
//
// The thread may hold a lock then. If a signal handler interrupts it and calls close(), for example, Culkan's
// hook must not wait for the same lock.
class InsideCulkan {
public:
    InsideCulkan() { t_inside_culkan = true; }
    ~InsideCulkan() { t_inside_culkan = before_; }
    InsideCulkan(const InsideCulkan &)            = delete;
    InsideCulkan &operator=(const InsideCulkan &) = delete;

private:
    const bool before_ = t_inside_culkan;
};

} // namespace culkan

// The hooks for ioctl() and close(), through which the backend sees what CUDA and Vulkan ask of the
// kernel driver.
#pragma once

namespace culkan {

// From now on, the hooks pass the calls of this process to the driver of its session. Before that they only
// call the real functions, and so they do in the child of a fork() until it calls this, too.
void start_hooks();

} // namespace culkan

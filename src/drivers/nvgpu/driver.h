// The backend for Jetson.
//
// CUDA and Vulkan make their calls through the same library here. So it tells them apart by what they
// do with their files: only Vulkan sets up depth culling, and only CUDA has groups for async compute
// that contain no graphics.
#pragma once

#include "core/driver.h"

#include <memory>

namespace culkan {
class Platform;
class Session;
} // namespace culkan

namespace culkan::nvgpu {

std::unique_ptr<Driver> make_driver(Session &session, Platform &platform);

} // namespace culkan::nvgpu

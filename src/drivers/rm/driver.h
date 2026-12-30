// The backend for desktop and server GPUs.
#pragma once

#include "core/driver.h"

#include <memory>

namespace culkan {
class Platform;
class Session;
} // namespace culkan

namespace culkan::rm {

std::unique_ptr<Driver> make_driver(Session &session, Platform &platform);

} // namespace culkan::rm

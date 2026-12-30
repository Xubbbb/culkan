// Picks the backend for the kernel driver of this machine.
#pragma once

#include "core/driver.h"

#include <memory>

namespace culkan {

class Platform;
class Session;

// Both must outlive the driver.
std::unique_ptr<Driver> make_driver(Session &session, Platform &platform);

} // namespace culkan

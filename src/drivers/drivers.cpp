#include "drivers/drivers.h"

#include "drivers/nvgpu/driver.h"
#include "drivers/rm/driver.h"
#include "platform/platform.h"

namespace culkan {

std::unique_ptr<Driver> make_driver(Session &session, Platform &platform) {
    // Jetson has the other driver's device files too, but nothing uses them. So look for its own.
    return platform.has_device("/dev/nvgpu/igpu0/ctrl") ? nvgpu::make_driver(session, platform)
                                                        : rm::make_driver(session, platform);
}

} // namespace culkan

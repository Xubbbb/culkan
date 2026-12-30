// One GPU that the program uses.
#pragma once

#include "arch/chip.h"
#include "arch/quota.h"
#include "core/sharing.h"

#include <string>

namespace culkan {

// What the driver backend finds out about a GPU.
struct GpuInfo {
    const Chip *chip = nullptr; // null if Culkan does not support it, or if it cannot tell
    Topology    topology;
    std::string address; // on the PCI bus, such as "0000:01:00.0". On Jetson it is "igpu0".
};

struct Gpu {
    Gpu(const GpuInfo &found, bool share) : info(found), sharing(share) {}

    const GpuInfo info;
    Sharing       sharing;
};

} // namespace culkan

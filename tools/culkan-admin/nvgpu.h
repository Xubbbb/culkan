// The calls into nvgpu, NVIDIA's kernel driver for Jetson, that culkan-admin makes.
//
// drivers/nvgpu/structures.h explains how the driver works, and has the call that describes the GPU. This file
// only adds what Culkan itself does not need: the calls for profilers.
#pragma once

#include "culkan-admin/connection.h"
#include "drivers/nvgpu/structures.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <sys/ioctl.h>

namespace culkan::admin::nvgpu {

using namespace culkan::nvgpu;

// This file takes the same calls as the one for debuggers, but without a program to debug.
constexpr const char *kProfilerPath = "/dev/nvgpu/igpu0/prof";

// NVGPU_DBG_GPU_IOCTL_REG_OPS: reads and writes registers.
struct AccessRegistersArgs {
    struct Access { // nvgpu_dbg_gpu_reg_op
        static constexpr uint8_t kRead  = 0;
        static constexpr uint8_t kWrite = 1;

        uint8_t  operation;
        uint8_t  type;
        uint8_t  status;
        uint8_t  quad;
        uint32_t group;
        uint32_t subgroup;
        uint32_t address;
        uint32_t value;
        uint32_t value_high;
        uint32_t changed_bits; // for writing
        uint32_t changed_bits_high;
    };

    uint64_t accesses; // the address of the first one
    uint32_t count;
    uint32_t others;
};
constexpr uint32_t kAccessRegisters = _IOWR('D', 2, AccessRegistersArgs);
constexpr size_t   kMostRegisters   = 1024; // in one call: NVGPU_IOCTL_DBG_REG_OPS_LIMIT
static_assert(sizeof(AccessRegistersArgs::Access) == 32 && sizeof(AccessRegistersArgs) == 16);

// NVGPU_DBG_GPU_IOCTL_POWERGATE: may the GPU save power, and go to sleep when it has nothing to do? Closing the
// file sets this back.
struct SetPowerSavingArgs {
    static constexpr uint32_t kOff = 2;

    uint32_t mode;
};
constexpr uint32_t kSetPowerSaving = _IOWR('D', 4, SetPowerSavingArgs);
static_assert(sizeof(SetPowerSavingArgs) == 4);

// The driver has a list of registers for profilers, and refuses all others, including ours. It accepts them
// while this setting is 1.
constexpr const char *kAllowAllRegisters = "/sys/devices/platform/gpu.0/allow_all";

// nvmap, the driver for the GPU's memory, lists the processes that use it in this file.
constexpr const char *kMemoryUsers = "/sys/kernel/debug/nvmap/iovmm/clients";

// Connects to the GPU of a Jetson.
std::unique_ptr<Connection> connect(System &system, const std::string &which);

} // namespace culkan::admin::nvgpu

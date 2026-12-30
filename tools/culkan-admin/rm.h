// The calls into NVIDIA's kernel driver for desktop and server GPUs (RM) that culkan-admin makes.
//
// drivers/rm/structures.h explains how the driver works, and describes most of these calls. This file only
// adds what Culkan itself does not need. It is the same in all driver versions from 535 to 610.
#pragma once

#include "culkan-admin/connection.h"
#include "drivers/rm/structures.h"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace culkan::admin::rm {

using namespace culkan::rm;

// ---- Three more commands ----

// Which graphics engine a command is for. All zero is right for a GPU that MIG has not divided.
struct Engine { // NV0080_CTRL_GR_ROUTE_INFO
    uint32_t flags;
    uint64_t engine;
};

// NV2080_CTRL_CMD_GR_GET_INFO: returns numbers that describe the graphics engine.
constexpr uint32_t kDescribeEngine = 0x20801201;

struct EngineParameters {
    struct Number {
        uint32_t which;
        uint32_t value;
    };
    static constexpr uint32_t kGpcs       = 0x07; // ..._SHADER_PIPE_COUNT: those that work
    static constexpr uint32_t kTpcsPerGpc = 0x17; // ..._LITTER_NUM_TPC_PER_GPC: working or not

    uint32_t count;
    Number  *numbers;
    Engine   engine;
};
static_assert(sizeof(EngineParameters) == 32 && offsetof(EngineParameters, engine) == 16);

// NV2080_CTRL_CMD_GPU_EXEC_REG_OPS: reads and writes registers, which only root may do.
constexpr uint32_t kAccessRegisters = 0x20800122;

struct RegisterParameters {
    struct Access { // NV2080_CTRL_GPU_REG_OP
        static constexpr uint8_t kRead  = 0;
        static constexpr uint8_t kWrite = 1;

        uint8_t  operation;
        uint8_t  type;
        uint8_t  status;
        uint8_t  quad;
        uint32_t group;
        uint32_t subgroup;
        uint32_t address;
        uint32_t value_high;
        uint32_t value;
        uint32_t changed_bits_high;
        uint32_t changed_bits; // for writing
    };

    uint32_t client; // these two are for registers that belong to a channel
    uint32_t channel;
    uint32_t skip_invalid; // 0: do nothing at all if one of the accesses is not possible
    uint32_t unused[2];
    uint32_t count;
    Access  *accesses;
    Engine   engine;
};
static_assert(sizeof(RegisterParameters::Access) == 32);
static_assert(sizeof(RegisterParameters) == 48 && offsetof(RegisterParameters, accesses) == 24);

// NV2080_CTRL_CMD_GPU_GET_PIDS: which processes have created an object of this type on the GPU?
constexpr uint32_t kGetProcesses = 0x2080018d;

struct ProcessesParameters {
    uint32_t kind; // ..._GET_PIDS_ID_TYPE_CLASS, which is 0
    uint32_t type;
    uint32_t count;
    uint32_t processes[950];
};
static_assert(sizeof(ProcessesParameters) == 3812);

// The types of the object for graphics commands. Each architecture has its own: TURING_A, AMPERE_A or AMPERE_B, ADA_A
constexpr uint32_t kGraphicsTypes[] = {0xc597, 0xc697, 0xc797, 0xc997};

// Connects to a desktop or server GPU.
std::unique_ptr<Connection> connect(System &system, const std::string &which);

} // namespace culkan::admin::rm

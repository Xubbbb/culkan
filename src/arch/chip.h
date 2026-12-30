// The GPUs Culkan supports, and how they differ. To support another one, add a row to the table in
// chip.cpp.
#pragma once

#include <cstdint>

namespace culkan {

// The architectures, by the numbers of NVIDIA's kernel driver.
constexpr uint32_t kTuring = 0x160;
constexpr uint32_t kAmpere = 0x170;
constexpr uint32_t kAda    = 0x190;

struct Chip {
    const char *name;

    // The numbers by which NVIDIA's kernel driver identifies the chip.
    uint32_t architecture;
    uint32_t implementation;

    // Has Culkan been tested on this chip?
    bool tested;

    // Vulkan's driver gives each subcontext a slot in a small buffer, where the GPU saves and
    // restores some state whenever it switches between subcontexts. CUDA then needs the buffer at
    // the same address, or the GPU faults.
    bool has_switch_buffer;
};

// Returns null if Culkan does not support the chip.
const Chip *find_chip(uint32_t architecture, uint32_t implementation);

} // namespace culkan

// The commands that Culkan gives to the GPU.
//
// A driver backend runs them in the graphics context. They need no special rights. NVIDIA's public
// headers define them the same way for Turing, Ampere and Ada (open-gpu-doc, classes/compute/clc5c0.h to
// clc9c0.h, and classes/host/clc46f.h to clc76f.h). Only the mode needs another command on Turing.
#pragma once

#include "culkan/culkan.h"

#include <array>
#include <cstdint>

namespace culkan {

// Selects the compute object of a channel for the commands below. A channel needs this once, before them.
// `type` is the type of the object, such as ADA_COMPUTE_A.
std::array<uint32_t, 2> object_commands(uint32_t type);

// Limits CUDA to `tpcs` TPCs. The GPU does not stop to apply it.
std::array<uint32_t, 2> quota_commands(unsigned tpcs, culkan_cap_t cap);

// Selects the mode. The GPU first finishes the work it has already started, so use it sparingly.
// `compute_type` is the type of the channel's compute object.
std::array<uint32_t, 5> mode_commands(culkan_mode_t mode, uint32_t compute_type);

// Takes the GPU's macro engine out of the subcontext in which it was used last, and into that of this
// channel. It changes nothing else. docs/architecture.md says what this is good for ("When one side ends").
std::array<uint32_t, 2> take_macro_engine_commands();

// From now on, the macro engine drops its state when it leaves a subcontext, instead of saving it. This counts for
// the whole context.
std::array<uint32_t, 2> drop_macro_engine_state_commands();

// Makes the GPU write a number to an address when it has finished everything before this. The address is
// one in the address space of the channel.
std::array<uint32_t, 6> report_commands(uint64_t address, uint32_t number);

} // namespace culkan

#include "arch/chip.h"

namespace culkan {
namespace {

constexpr uint32_t kAnyImplementation = UINT32_MAX;

// The first row that matches is used, so the last three only apply to untested chips.
//
// The command that sets up a switch buffer (SET_MME_SWITCH_STATE) came with the GA10x chips. NVIDIA's public
// headers have it for the compute work of those and of Ada, but not for GA100 or Turing.
constexpr Chip kChips[] = {
    {.name              = "AD102", // RTX 4090
     .architecture      = kAda,
     .implementation    = 0x2,
     .tested            = true,
     .has_switch_buffer = true},

    {.name              = "GA100", // A100, A800
     .architecture      = kAmpere,
     .implementation    = 0x0,
     .tested            = true,
     .has_switch_buffer = false},

    {.name              = "GA10B", // Jetson Orin
     .architecture      = kAmpere,
     .implementation    = 0xb,
     .tested            = true,
     .has_switch_buffer = true},

    {.name              = "Ada",
     .architecture      = kAda,
     .implementation    = kAnyImplementation,
     .tested            = false,
     .has_switch_buffer = true},

    {.name              = "Ampere",
     .architecture      = kAmpere,
     .implementation    = kAnyImplementation,
     .tested            = false,
     .has_switch_buffer = true},

    {.name              = "Turing",
     .architecture      = kTuring,
     .implementation    = kAnyImplementation,
     .tested            = false,
     .has_switch_buffer = false},
};

} // namespace

const Chip *find_chip(uint32_t architecture, uint32_t implementation) {
    for (const Chip &chip : kChips)
        if (chip.architecture == architecture && (chip.implementation == implementation ||
                                                  chip.implementation == kAnyImplementation))
            return &chip;
    return nullptr;
}

} // namespace culkan

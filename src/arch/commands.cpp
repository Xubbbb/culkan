#include "arch/commands.h"

namespace culkan {
namespace {

// Methods of the compute class.
constexpr uint32_t kAtomicBegin     = 0x0148; // The commands from here to kAtomicEnd run as one.
constexpr uint32_t kAtomicEnd       = 0x014c;
constexpr uint32_t kSetSmScgControl = 0x01e8; // The mode: 1 is intra-SM, 0 is inter-SM.
constexpr uint32_t kSetScgControl   = 0x0270; // The quota.

// Turing chips have a bug in the command for the mode. NVIDIA's driver gives the same value to the firmware of
// the GPU there, which then selects the mode (SET_FALCON10).
constexpr uint32_t kSetModeOnTuring = 0x0528;
constexpr uint32_t kTuringCompute   = 0xc5c0; // TURING_COMPUTE_A, the type of compute objects on these chips

// A memory barrier for the macro engine (NVIDIA calls that MME). It does nothing by itself, but the engine has
// to enter our subcontext for it. This works with all commands for the memory accesses of the engine, but the
// others change something.
constexpr uint32_t kMacroEngineBarrier = 0x056c;

// Says how the macro engine saves its state when it leaves a subcontext (SET_MME_SWITCH_STATE). Vulkan's driver
// does this for each queue. 0 means that the state is dropped, as in a new context.
constexpr uint32_t kSaveMacroEngineState = 0x01ec;

// Methods of the channel itself.
constexpr uint32_t kSetObject = 0x0000; // selects the object that gets the commands of a subchannel
constexpr uint32_t kSemaphore = 0x005c; // writes a number to memory. Takes five words.

// This one waits until earlier work has finished.
constexpr uint32_t kWaitForIdle = 0x0078;
constexpr uint32_t kComputeWork = 0;
constexpr uint32_t kAllWork     = 1;

// Part of the quota: lets CUDA use every TPC while there is no graphics work.
constexpr uint32_t kOnlyBesideGraphics = 1u << 24;

// The last word of the semaphore: write the number, but wait for earlier work before that.
constexpr uint32_t kWriteWhenIdle = 1u | 1u << 20;

// Commands name a subchannel instead of an object. NVIDIA's drivers use this one for compute objects, too.
constexpr uint32_t kComputeSubchannel = 1;

// Starts a command that writes the next `count` words to `method` and the ones after it.
constexpr uint32_t write(uint32_t method, uint32_t count) {
    return 1u << 29 | count << 16 | kComputeSubchannel << 13 | method >> 2;
}

// A one-word command that carries a small value itself.
constexpr uint32_t write_value(uint32_t method, uint32_t value) {
    return 4u << 29 | value << 16 | kComputeSubchannel << 13 | method >> 2;
}

} // namespace

std::array<uint32_t, 2> object_commands(uint32_t type) { return {write(kSetObject, 1), type}; }

std::array<uint32_t, 2> quota_commands(unsigned tpcs, culkan_cap_t cap) {
    return {write(kSetScgControl, 1), tpcs | (cap == CULKAN_CAP_ALWAYS ? 0 : kOnlyBesideGraphics)};
}

std::array<uint32_t, 5> mode_commands(culkan_mode_t mode, uint32_t compute_type) {
    const uint32_t select_mode = compute_type == kTuringCompute ? kSetModeOnTuring : kSetSmScgControl;
    return {
        write_value(kAtomicBegin, 0),
        write_value(kWaitForIdle, kAllWork),
        write_value(select_mode, mode == CULKAN_INTRA_SM ? 1 : 0),
        write_value(kWaitForIdle, kComputeWork),
        write_value(kAtomicEnd, 0),
    };
}

std::array<uint32_t, 2> take_macro_engine_commands() { return {write(kMacroEngineBarrier, 1), 0}; }

std::array<uint32_t, 2> drop_macro_engine_state_commands() { return {write(kSaveMacroEngineState, 1), 0}; }

std::array<uint32_t, 6> report_commands(uint64_t address, uint32_t number) {
    const auto low  = static_cast<uint32_t>(address);
    const auto high = static_cast<uint32_t>(address >> 32);
    return {write(kSemaphore, 5), low, high, number, 0, kWriteWhenIdle};
}

} // namespace culkan

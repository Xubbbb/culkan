// Culkan's own channel on Jetson.
#pragma once

#include "drivers/nvgpu/calls.h"
#include "drivers/own_channel.h"

#include <optional>
#include <vector>

namespace culkan::nvgpu {

class NvgpuOwnChannel final : public OwnChannel {
public:
    // The graphics context that the channel goes into.
    struct Place {
        int      group         = -1; // a file, and so is the address space
        int      address_space = -1;
        int      run_list      = 0;
        uint32_t compute_type  = 0;
        Topology gpu;
    };

    NvgpuOwnChannel(const Place &place, const Calls &calls, const Partition &partition);

private:
    struct SharedMemory;

    std::optional<SharedWord> create() override;
    void                      remove(bool gpu_is_stuck) override;
    Submitted                 submit(const std::vector<uint32_t> &commands) override;

    uint64_t address_of(const void *part) const;

    const Place  place_;
    const Calls &calls_;

    std::optional<int>         channel_;
    std::optional<uint32_t>    subcontext_;
    std::optional<Calls::Page> page_;
    SharedMemory              *shared_    = nullptr; // what is in that page
    uint32_t                   next_slot_ = 0;       // in there
};

} // namespace culkan::nvgpu

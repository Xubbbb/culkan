// Culkan's own channel on desktop and server GPUs.
//
// The channel has a ring buffer in memory that it shares with the GPU. The ring has an entry for each send,
// which says where its commands are.
#pragma once

#include "drivers/own_channel.h"
#include "drivers/rm/calls.h"

#include <optional>
#include <string>
#include <vector>

namespace culkan::rm {

class RmOwnChannel final : public OwnChannel {
public:
    // Where the channel goes, and which types of objects it needs. They are the ones that Vulkan uses
    // itself.
    struct Place {
        ClientId    client;
        Handle      device        = 0;
        Handle      subdevice     = 0;
        Handle      group         = 0;
        Handle      address_space = 0;
        uint32_t    channel_type  = 0;
        uint32_t    compute_type  = 0;
        uint32_t    doorbell_type = 0;
        std::string gpu_file; // such as "/dev/nvidia0"
        Topology    gpu;
    };

    RmOwnChannel(const Place &place, const Calls &calls, const Partition &partition);

private:
    std::optional<SharedWord> create() override;
    void                      remove(bool gpu_is_stuck) override;
    Submitted                 submit(const std::vector<uint32_t> &commands) override;

    // The memory that the channel shares with the GPU, from `offset` on.
    uint32_t *memory(size_t offset) const { return memory_ + offset / sizeof(uint32_t); }

    const Place  place_;
    const Calls &calls_;

    std::vector<Handle> objects_; // in the order in which they were created
    uint32_t           *memory_          = nullptr;
    uint64_t            address_         = 0; // where the GPU finds that memory
    uint32_t           *doorbell_page_   = nullptr;
    uint32_t            doorbell_number_ = 0;
    uint32_t            next_slot_       = 0; // in the ring
};

} // namespace culkan::rm

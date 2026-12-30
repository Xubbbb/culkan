// The calls that Culkan makes by itself.
//
// If the driver refuses one, the log says which, and the function returns false or nothing. Address
// spaces, channel groups and channels are all given as files.
#pragma once

#include "core/gpu.h"
#include "drivers/nvgpu/structures.h"
#include "drivers/own_channel.h"

#include <cstdint>
#include <optional>

namespace culkan {
class Platform;
} // namespace culkan

namespace culkan::nvgpu {

class Calls {
public:
    explicit Calls(Platform &platform) : platform_(platform) {}

    // ---- About the GPU ----

    struct Igpu {
        GpuInfo  info;
        uint32_t compute_type = 0; // the type of its compute objects
    };
    Igpu describe_gpu() const;

    // ---- Subcontexts ----

    // Creates a subcontext for compute work in a group. Its channels must use the address space.
    std::optional<uint32_t> create_subcontext(int group, int address_space) const;
    void                    delete_subcontext(int group, uint32_t subcontext) const;

    // ---- Channels ----

    std::optional<int> create_channel(int run_list, int address_space) const;
    void               close_channel(int channel) const;

    bool add_channel(int group, int channel, uint32_t subcontext) const;
    void remove_channel(int group, int channel) const; // The GPU must have run all its commands.

    // Starts a channel that is in a group, with a compute object. The driver manages its ring, which
    // needs two entries for each submission.
    bool start_channel(int channel, uint32_t ring_entries, uint32_t compute_type) const;

    // ---- Memory for the CPU and the GPU ----

    static constexpr uint32_t kPageSize = 4096;

    struct Page {
        void    *on_cpu = nullptr;
        uint64_t on_gpu = 0; // its address in the address space
    };
    std::optional<Page> allocate_page(int address_space) const;
    void                free_page(int address_space, const Page &page) const;

    // ---- Vulkan's memory for CUDA ----

    // Maps memory into one more address space, in the way and at the address that `mapping` says.
    bool map_there_too(int address_space, MapOnGpuArgs mapping, uint64_t size) const;
    void unmap_there(int address_space, uint64_t address, uint64_t size) const;

    // ---- Commands ----

    // Gives the GPU commands that are at an address in the channel's address space.
    Submitted submit(int channel, uint64_t address, size_t words) const;

private:
    template <typename Args> bool call(int file, uint32_t request, Args &args) const;
    std::optional<int>            allocate_file() const;

    Platform &platform_;
};

} // namespace culkan::nvgpu

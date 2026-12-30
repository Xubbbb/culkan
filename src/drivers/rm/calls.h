// The calls that Culkan makes by itself.
//
// If the driver refuses to create, map or start something, the log says what, and the function
// returns false, null or 0. RM never uses 0 as a handle or as an address.
#pragma once

#include "core/gpu.h"
#include "drivers/rm/structures.h"

#include <optional>
#include <string>

namespace culkan {
class Platform;
} // namespace culkan

namespace culkan::rm {

// A client, on whose behalf a call is made. The driver only accepts it through the file that the
// client was created with.
struct ClientId {
    int    file   = -1;
    Handle handle = 0;
};

// Arguments for the driver, and space behind them.
//
// Some calls do not tell the driver how large the arguments are. It then reads and writes as much as its own
// version of the structure has. Newer versions have added fields, or made a list longer, so this leaves room
// for that. The driver takes the zeros in there as "nothing special".
template <typename Args> struct WithRoom {
    Args known{};
    char unknown[sizeof(Args) + 512]{};
};

// An address space that CUDA has registered with nvidia-uvm.
struct UvmSpace {
    int      file = -1; // of nvidia-uvm. Each has its own set of address spaces, one for each GPU.
    GpuUuid  gpu  = {};
    ClientId client; // the one that created the address space
    Handle   handle = 0;
};

class Calls {
public:
    explicit Calls(Platform &platform) : platform_(platform) {}

    // ---- About the driver ----

    // Asks the driver for its version. Returns nothing if there is no answer.
    std::optional<Version> ask_version() const;

    // Some of the calls depend on the version, so this has to come before them.
    void set_version(Version version) { version_ = version; }

    // ---- About a GPU ----

    struct GpuDescription {
        GpuInfo     info;
        std::string file; // such as "/dev/nvidia0"
    };

    // Describes the GPU that a subdevice belongs to. `number` is the driver's number for the GPU.
    GpuDescription describe_gpu(ClientId client, Handle subdevice, uint32_t number) const;

    // ---- Objects ----

    // Creates an object below `parent`, and returns its handle. `what` is for the log.
    //
    template <typename Parameters>
    Handle create(ClientId client, Handle parent, uint32_t type, const Parameters &parameters,
                  const char *what) const {
        WithRoom<Parameters> all{parameters};
        return create_with(client, parent, type, &all, what);
    }
    Handle create(ClientId client, Handle parent, uint32_t type, const char *what) const {
        return create_with(client, parent, type, nullptr, what);
    }

    // Gives an object of another client a second handle in this one.
    Handle duplicate(ClientId client, Handle parent, Handle from_client, Handle object,
                     const char *what) const;

    void free(ClientId client, Handle object) const;

    // ---- Channels ----

    // Creates a channel for graphics and compute work. `control_memory` and `control_offset` say
    // where the GPU looks how far the ring is filled.
    Handle create_channel(ClientId client, Handle group, uint32_t type,
                          const ChannelParametersStart &start, Handle control_memory,
                          uint64_t control_offset) const;

    // Lets the GPU run a channel, and returns the number that rings the doorbell for it.
    std::optional<uint32_t> start_channel(ClientId client, Handle channel) const;

    // Starts a channel in the way in which CUDA wanted to start its group. Returns the driver's
    // status, for CUDA.
    uint32_t start_channel_of_cuda(ClientId client, Handle channel, const ControlArgs &group) const;

    // ---- Memory ----

    // Maps memory at an address that the driver chooses from a range, and returns the address.
    uint64_t map_on_gpu(ClientId client, Handle device, Handle range, Handle memory,
                        uint64_t size) const;

    // Lets the CPU access an object. `path` is the device file that the object is mapped through.
    void *map_for_cpu(ClientId client, Handle parent, Handle object, size_t size, uint32_t flags,
                      const std::string &path) const;
    void  unmap(void *address, size_t size) const;

    // Reserves addresses in all address spaces of a file of nvidia-uvm, maps memory there in one of
    // them, and gives the addresses back. The last also unmaps what is there.
    bool reserve_for_cuda(int uvm_file, uint64_t address, uint64_t size) const;
    bool map_for_cuda(const UvmSpace &space, Handle memory, uint64_t address, uint64_t size) const;
    void unmap_for_cuda(int uvm_file, uint64_t address, uint64_t size) const;

private:
    void describe_chip(GpuInfo &info, ClientId client, Handle subdevice) const;
    void find_card(GpuDescription &gpu, ClientId client, uint32_t number) const;

    Handle create_with(ClientId client, Handle parent, uint32_t type, void *parameters,
                       const char *what) const;

    template <typename Args> bool     call(int file, Args &args) const;
    template <typename Args> uint32_t call_rm(int file, Args &args) const;
    template <typename Args> uint32_t call_uvm(int file, WithRoom<Args> &args) const;
    template <typename Parameters>
    uint32_t control(ClientId client, Handle object, uint32_t command, Parameters &parameters) const;

    Platform &platform_;
    Version   version_ = kNewestVersion;
};

} // namespace culkan::rm

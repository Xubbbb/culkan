// What CUDA and Vulkan have created so far. Programs create very many objects, and this only
// remembers those that matter to Culkan.
//
// Nothing in here is protected against other threads. The driver class takes care of that.
#pragma once

#include "drivers/own_channel.h"
#include "drivers/rm/calls.h"

#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace culkan::rm {

// A GPU on which CUDA or Vulkan has created a context.
struct KnownGpu {
    GpuInfo     info;
    std::string file; // such as "/dev/nvidia0"

    // The session's record of it. Null until the program uses the GPU. Vulkan's driver creates some
    // contexts for itself before the program has chosen a GPU, so these do not count.
    Gpu *record = nullptr;
};

// The buffer where the GPU saves some state when it switches between subcontexts (see arch/chip.h).
struct SwitchBuffer {
    static constexpr uint64_t kSize = 0x3000;

    Handle   memory  = 0;
    uint64_t address = 0; // in Vulkan's address space
};

struct Device {
    uint32_t gpu           = 0; // the driver's number for it
    Handle   subdevice     = 0;
    uint32_t doorbell_type = 0; // the type of Vulkan's doorbell object

    // Vulkan's memory that could be a switch buffer, and the last of it that was mapped.
    std::set<Handle>            possible_switch_buffers;
    std::optional<SwitchBuffer> last_switch_buffer;

    // While Vulkan sets up a queue, this is the memory that it has allocated for that.
    std::optional<std::vector<Handle>> memory_for_queue;
};

struct Client {
    int                      file = -1; // the one that it was created with
    std::map<Handle, Device> devices;
};

struct Channel {
    uint32_t type          = 0;
    bool     async_compute = false;
};

// A channel group of Vulkan. The driver creates several for one VkDevice, but only one of them has
// async compute channels. That is the one that CUDA can join, and the one that gets a quota.
struct GraphicsContext {
    uint64_t  number = 0; // Unlike a handle, this is never used again.
    KnownGpu *gpu    = nullptr;
    ClientId  client;
    Handle    device        = 0;
    Handle    group         = 0;
    Handle    address_space = 0;

    std::map<Handle, Channel>   channels;
    std::optional<SwitchBuffer> switch_buffer;

    // Can CUDA join? This is decided when Vulkan creates the first async compute channel. If
    // core/sharing.h does not want it then, or if it is not possible, the context is unsuitable.
    enum class State { Undecided, Ready, Unsuitable };
    State state = State::Undecided;

    bool has_channel_without_subcontext = false;
    bool saves_depth_culling            = false;

    // Null until Vulkan has set up the first async compute channel.
    std::shared_ptr<OwnChannel> own_channel;

    // The memory that was allocated for the queues. Each queue starts with commands that are in a
    // part of it. Vulkan frees that part when the GPU has run them.
    std::set<Handle> memory_of_queues;
};

// The channel group that CUDA creates for the kernels of one CUDA context.
struct CudaGroup {
    const KnownGpu *gpu = nullptr;
    ClientId        client;
    Handle          device = 0;
    Handle          group  = 0;

    // If the CUDA context has joined a graphics context, this is Vulkan's group as a handle in CUDA's
    // client. CUDA's subcontext and channels are in there, and the group that CUDA has created stays
    // empty.
    Handle           joined_group      = 0;
    Handle           joined_subcontext = 0; // 0 once it has ended
    std::set<Handle> joined_channels;

    // If the graphics context has a switch buffer, Culkan's channel in there. This is already set when the CUDA
    // context starts to join.
    std::shared_ptr<OwnChannel> own_channel;

    // How core/sharing.h refers to the CUDA context.
    CudaContext id() const { return CudaContext{client.handle} << 32 | group; }
};

struct Objects {
    std::map<Handle, Client>     clients;
    std::vector<GraphicsContext> graphics_contexts;
    std::vector<CudaGroup>       cuda_groups;

    // ---- Finding something. These return null if there is no such thing. ----

    Client          *find_client(Handle client);
    Device          *find_device(Handle client, Handle device);
    GraphicsContext *find_context(uint64_t number);
    GraphicsContext *find_context(Handle client, Handle group);
    GraphicsContext *find_context_of_channel(Handle client, Handle channel);
    GraphicsContext *find_context_in_state(const KnownGpu &gpu, GraphicsContext::State state);
    CudaGroup       *find_cuda_group(Handle client, Handle group);

    // ---- What Vulkan does ----

    void memory_allocated(Handle client, Handle device, Handle memory, bool could_be_switch_buffer);
    void memory_mapped(Handle client, Handle device, Handle memory, uint64_t address);

    // Vulkan has created a channel group. If it needs a switch buffer, that is the last one that was
    // mapped before.
    void context_created(GraphicsContext context);

    // Vulkan has set up an async compute channel, which completes a queue. Everything that was
    // allocated since the last channel group is for this queue.
    void queue_completed(GraphicsContext &context);

    // ---- What is freed ----

    struct Ended {
        std::vector<GraphicsContext> graphics_contexts;
        std::vector<CudaGroup>       cuda_groups;

        // If the object was memory of a queue, Culkan's channel in the queue's context.
        std::shared_ptr<OwnChannel> channel_of_queue;

        // If subcontexts of CUDA end that have a switch buffer, Culkan's channels in their contexts.
        std::vector<std::shared_ptr<OwnChannel>> channels_beside_cuda;

        // The same if Vulkan's part of such a context ends, but CUDA stays in there.
        std::vector<std::shared_ptr<OwnChannel>> channels_left_to_cuda;
    };

    // Forgets an object and everything below it, and returns what ends with it. A graphics context
    // already ends with the first of its channels, or with its switch buffer. This has to come
    // before the driver frees the object, because a new one can get the same handle right after that.
    Ended forget(Handle client, Handle object);

private:
    uint64_t contexts_so_far_ = 0;
};

} // namespace culkan::rm

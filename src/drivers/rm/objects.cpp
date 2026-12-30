#include "drivers/rm/objects.h"

#include <algorithm>
#include <iterator>
#include <utility>

namespace culkan::rm {
namespace {

// Vulkan allocates a few dozen pieces of memory for a queue. If there are more than this, it is not
// setting up a queue any more, and the program is allocating its own memory.
constexpr size_t kMostMemoryForQueue = 256;

template <typename Value> Value *find_in(std::map<Handle, Value> &values, Handle handle) {
    const auto found = values.find(handle);
    return found == values.end() ? nullptr : &found->second;
}

template <typename Value, typename Condition>
Value *find_in(std::vector<Value> &values, Condition matches) {
    const auto found = std::find_if(values.begin(), values.end(), matches);
    return found == values.end() ? nullptr : &*found;
}

// Removes the values that match, and returns them.
template <typename Value, typename Condition>
std::vector<Value> take_from(std::vector<Value> &values, Condition matches) {
    const auto first = std::stable_partition(values.begin(), values.end(),
                                             [&](const Value &value) { return !matches(value); });
    std::vector<Value> taken(std::make_move_iterator(first), std::make_move_iterator(values.end()));
    values.erase(first, values.end());
    return taken;
}

} // namespace

// ---- Finding something ----

Client *Objects::find_client(Handle client) { return find_in(clients, client); }

Device *Objects::find_device(Handle client, Handle device) {
    Client *owner = find_client(client);
    return owner ? find_in(owner->devices, device) : nullptr;
}

GraphicsContext *Objects::find_context(uint64_t number) {
    return find_in(graphics_contexts,
                   [&](const GraphicsContext &context) { return context.number == number; });
}

GraphicsContext *Objects::find_context(Handle client, Handle group) {
    return find_in(graphics_contexts, [&](const GraphicsContext &context) {
        return context.client.handle == client && context.group == group;
    });
}

GraphicsContext *Objects::find_context_of_channel(Handle client, Handle channel) {
    return find_in(graphics_contexts, [&](const GraphicsContext &context) {
        return context.client.handle == client && context.channels.contains(channel);
    });
}

GraphicsContext *Objects::find_context_in_state(const KnownGpu &gpu, GraphicsContext::State state) {
    return find_in(graphics_contexts, [&](const GraphicsContext &context) {
        return context.gpu == &gpu && context.state == state;
    });
}

CudaGroup *Objects::find_cuda_group(Handle client, Handle group) {
    return find_in(cuda_groups, [&](const CudaGroup &candidate) {
        return candidate.client.handle == client && candidate.group == group;
    });
}

// ---- What Vulkan does ----

void Objects::memory_allocated(Handle client, Handle device, Handle memory,
                               bool could_be_switch_buffer) {
    Device *owner = find_device(client, device);
    if (!owner) return;
    if (could_be_switch_buffer) owner->possible_switch_buffers.insert(memory);
    if (!owner->memory_for_queue) return;
    owner->memory_for_queue->push_back(memory);
    if (owner->memory_for_queue->size() > kMostMemoryForQueue) owner->memory_for_queue.reset();
}

void Objects::memory_mapped(Handle client, Handle device, Handle memory, uint64_t address) {
    Device *owner = find_device(client, device);
    if (owner && owner->possible_switch_buffers.contains(memory))
        owner->last_switch_buffer = {memory, address};
}

void Objects::context_created(GraphicsContext context) {
    Device *owner = find_device(context.client.handle, context.device);
    if (!owner) return;
    context.number = ++contexts_so_far_;
    // Without this question, any other memory of the same size would count as one.
    const Chip *chip = context.gpu->info.chip;
    if (chip && chip->has_switch_buffer) context.switch_buffer = owner->last_switch_buffer;
    graphics_contexts.push_back(std::move(context));
    owner->memory_for_queue.emplace();
}

void Objects::queue_completed(GraphicsContext &context) {
    Device *owner = find_device(context.client.handle, context.device);
    if (!owner || !owner->memory_for_queue) return;
    context.memory_of_queues.insert(owner->memory_for_queue->begin(),
                                    owner->memory_for_queue->end());
    owner->memory_for_queue.reset();
}

// ---- What is freed ----

Objects::Ended Objects::forget(Handle client, Handle object) {
    Client *owner = find_client(client);
    if (!owner) return {};

    Ended ended;
    ended.graphics_contexts = take_from(graphics_contexts, [&](const GraphicsContext &context) {
        return context.client.handle == client &&
               (object == client || object == context.device || object == context.group ||
                context.channels.contains(object) ||
                (context.switch_buffer && object == context.switch_buffer->memory));
    });
    const auto ends = [&](const CudaGroup &cuda) {
        return cuda.client.handle == client &&
               (object == client || object == cuda.device || object == cuda.group);
    };
    for (CudaGroup &cuda : cuda_groups) {
        const bool leaves = cuda.client.handle == client && object == cuda.joined_subcontext;
        if (!cuda.joined_subcontext || (!leaves && !ends(cuda))) continue;
        cuda.joined_subcontext = 0;
        if (cuda.own_channel) ended.channels_beside_cuda.push_back(cuda.own_channel);
    }
    ended.cuda_groups = take_from(cuda_groups, ends);
    for (const GraphicsContext &context : ended.graphics_contexts)
        if (context.own_channel && std::ranges::count(cuda_groups, context.own_channel, &CudaGroup::own_channel) > 0)
            ended.channels_left_to_cuda.push_back(context.own_channel);
    if (object == client) {
        clients.erase(client);
        return ended;
    }

    // The object is something smaller, such as a channel of CUDA or memory of Vulkan.
    owner->devices.erase(object);
    for (auto &[handle, device] : owner->devices) {
        device.possible_switch_buffers.erase(object);
        if (device.last_switch_buffer && device.last_switch_buffer->memory == object)
            device.last_switch_buffer.reset();
        if (device.memory_for_queue) std::erase(*device.memory_for_queue, object);
    }
    for (GraphicsContext &context : graphics_contexts) {
        if (context.client.handle == client && context.memory_of_queues.erase(object) > 0)
            ended.channel_of_queue = context.own_channel;
    }
    for (CudaGroup &cuda : cuda_groups)
        if (cuda.client.handle == client) cuda.joined_channels.erase(object);
    return ended;
}

} // namespace culkan::rm

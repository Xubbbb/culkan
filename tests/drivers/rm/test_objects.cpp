// What the backend remembers must not grow while a program creates and frees things.
#include "drivers/rm/objects.h"
#include "test.h"

using namespace culkan::rm;

TEST(nothing_is_remembered_after_it_has_been_freed) {
    constexpr Handle kClient = 1, kGpu = 2, kGroup = 3, kMemory = 4;

    Objects objects;
    objects.clients[kClient].devices[kGpu] = {};
    objects.memory_allocated(kClient, kGpu, kMemory, true);
    objects.memory_mapped(kClient, kGpu, kMemory, 0x1000);
    const Device &device = objects.clients[kClient].devices[kGpu];
    CHECK_EQ(device.possible_switch_buffers.size(), 1u);
    CHECK(device.last_switch_buffer.has_value());
    objects.forget(kClient, kMemory);
    CHECK(device.possible_switch_buffers.empty());
    CHECK(!device.last_switch_buffer.has_value());

    KnownGpu        gpu;
    GraphicsContext context;
    context.gpu           = &gpu;
    context.client.handle = kClient;
    context.device        = kGpu;
    context.group         = kGroup;
    objects.context_created(context);
    objects.memory_allocated(kClient, kGpu, kMemory, false);
    CHECK_EQ(device.memory_for_queue->size(), 1u);
    objects.forget(kClient, kMemory);
    CHECK(device.memory_for_queue->empty());

    objects.memory_allocated(kClient, kGpu, kMemory, false);
    objects.queue_completed(objects.graphics_contexts.front());
    CHECK_EQ(objects.graphics_contexts.front().memory_of_queues.size(), 1u);
    objects.forget(kClient, kMemory);
    CHECK(objects.graphics_contexts.front().memory_of_queues.empty());

    objects.forget(kClient, kGroup);
    CHECK(objects.graphics_contexts.empty());
    objects.forget(kClient, kGpu);
    CHECK(objects.clients[kClient].devices.empty());
    objects.forget(kClient, kClient);
    CHECK(objects.clients.empty());
}

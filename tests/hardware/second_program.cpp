// Another program that uses the GPU, without Culkan.
#include "test.h"
#include "vulkan_device.h"

#include <chrono>

TEST(draw_for_eight_seconds) {
    const auto   end = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    test::Vulkan vulkan;
    while (std::chrono::steady_clock::now() < end) vulkan.draw_much();
}

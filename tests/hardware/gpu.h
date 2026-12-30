// Which GPU the hardware tests use.
#pragma once

#include <cstdlib>
#include <string>

namespace test {

// Its number in the order of the PCI addresses, as in nvidia-smi. CUDA and Vulkan have to use the same GPU, and by
// default they do not count in the same order.
inline unsigned gpu_number() {
    const char *number = std::getenv("CULKAN_TEST_GPU");
    return number ? static_cast<unsigned>(std::stoul(number)) : 0;
}

} // namespace test

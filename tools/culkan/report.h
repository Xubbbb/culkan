// Turns a program's status into text for people.
#pragma once

#include "ipc/client.h"

#include <string>

namespace culkan::tool {

// Describes one GPU: whether CUDA shares Vulkan's context there, and how the GPU is partitioned.
std::string describe(const Reply &status);

} // namespace culkan::tool

// What Culkan says about the GPU.
#pragma once

#include "culkan/culkan.h"

#include <source_location>

namespace test {

culkan_status_t status();

// Waits until everything that this run has switched on is active. Fails the test if that does not happen.
void expect_active(std::source_location here = std::source_location::current());

} // namespace test

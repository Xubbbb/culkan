// Finds out which library makes a call.
#pragma once

#include "core/driver.h"

#include <string_view>

namespace culkan {

// The path of the library that contains this address. It is empty for the program itself, and for code
// that the program has generated.
const char *library_at(const void *address);

// Which side a library is on, judging by the name of its file.
Caller caller_from_path(std::string_view library);

// Which side the code at this address is on. This remembers its answers, because programs make their
// many calls from a few places.
Caller caller_at(const void *address);

// Mentions a library in the log if it calls NVIDIA's kernel driver, but belongs neither to CUDA nor to
// the graphics driver. `file` is the path of the file that it calls. Each library is mentioned once.
void mention_caller(const char *library, std::string_view file);

} // namespace culkan

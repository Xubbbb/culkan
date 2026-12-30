// Finds out which file a number stands for.
#pragma once

#include <string_view>

namespace culkan {

using PathBuffer = char[256];

// Returns the path of an open file, or what Linux shows for a file that has none, such as "socket:[4711]".
// The result is empty if there is no such file, and is in the buffer otherwise. Programs close files in
// signal handlers, too, so this does not allocate memory. It leaves errno alone.
std::string_view path_of(int file, PathBuffer &buffer);

} // namespace culkan

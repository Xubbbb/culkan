#include "platform/linux/path_of_file.h"

#include <cerrno>
#include <cstdio>
#include <unistd.h>

namespace culkan {

std::string_view path_of(int file, PathBuffer &buffer) {
    const int errno_before = errno;
    char      link[32];
    std::snprintf(link, sizeof link, "/proc/self/fd/%d", file);
    const ssize_t length = readlink(link, buffer, sizeof buffer);
    errno                = errno_before;
    return {buffer, length > 0 ? static_cast<size_t>(length) : 0};
}

} // namespace culkan

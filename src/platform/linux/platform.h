// The system calls that the backends need, for Linux.
#pragma once

#include "platform/platform.h"

namespace culkan {

// None of this goes through Culkan's own hooks.
class LinuxPlatform final : public Platform {
public:
    int         driver_call(int file, unsigned long request, void *arguments) override;
    bool        has_device(const char *path) override;
    int         open_device(const char *path) override;
    void        close_device(int file) override;
    int         duplicate(int file) override;
    size_t      size_of(int file) override;
    void        set_environment(const char *name, const char *value) override;
    std::string path_of(int file) override; // leaves errno alone
    void       *map(int file, size_t size) override;
    void        unmap(void *address, size_t size) override;
};

} // namespace culkan

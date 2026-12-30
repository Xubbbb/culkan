// What the driver backends need from the operating system. The tests have a version of their own,
// which answers with recorded driver calls, so a backend can be tested without its GPU.
#pragma once

#include <cstddef>
#include <string>

namespace culkan {

class Platform {
public:
    virtual ~Platform() = default;

    // Calls the kernel driver, past Culkan's own hook. Returns what ioctl() returns.
    virtual int driver_call(int file, unsigned long request, void *arguments) = 0;

    // Is there such a device file? Only opening it can wake up the device.
    virtual bool has_device(const char *path) = 0;

    // Opens a device file such as "/dev/nvidia0". Returns -1 if that fails.
    virtual int  open_device(const char *path) = 0;
    virtual void close_device(int file) = 0;

    // Opens the same thing as an open file, so that it stays when the program closes that. Returns -1 if this
    // fails.
    virtual int duplicate(int file) = 0;

    // The size of the memory that an open file stands for, in bytes, or 0 if it stands for something else.
    virtual size_t size_of(int file) = 0;

    // Sets an environment variable of this process.
    virtual void set_environment(const char *name, const char *value) = 0;

    // The path of an open file. It tells a backend which device a call goes to.
    virtual std::string path_of(int file) = 0;

    // Maps the start of a device file, for reading and writing. Returns null if that fails.
    virtual void *map(int file, size_t size) = 0;
    virtual void  unmap(void *address, size_t size) = 0;
};

} // namespace culkan

// The functions of the C library through which libculkan.so reaches the kernel driver. The dynamic linker
// finds these before the real ones. What is for the driver goes to a stand-in, and everything else goes to
// the system.
#include "behind_culkan.h"

#include <atomic>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <fcntl.h>
#include <mutex>
#include <set>
#include <string>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace {

constinit std::atomic<culkan::Platform *> g_driver  = nullptr;
constinit std::atomic<pid_t>              g_process = 0; // that uses it

// The stand-in, or null if this process has none. A forked child has none, because one of the stand-in's
// threads may have held its lock.
culkan::Platform *driver() { return g_process == getpid() ? g_driver.load() : nullptr; }

// Is this a file of the driver? For real files, this does not need the stand-in's lock.
bool is_in_driver(int file) {
    const bool is_real = file < 0 || (file >= kFirstRealFile && file <= kLastRealFile);
    return !is_real && driver() && !driver()->path_of(file).empty();
}

// The addresses at which the driver's files are mapped.
class Mappings {
public:
    void add(void *address) {
        std::lock_guard lock(mutex_);
        addresses_.insert(address);
    }
    bool remove(void *address) {
        std::lock_guard lock(mutex_);
        return addresses_.erase(address) > 0;
    }

private:
    std::mutex       mutex_;
    std::set<void *> addresses_;
};
Mappings &mappings() {
    static Mappings &all = *new Mappings;
    return all;
}

} // namespace

void put_behind_culkan(culkan::Platform *stand_in) {
    g_driver  = stand_in;
    g_process = getpid();
}

#pragma GCC visibility push(default)
extern "C" {

int open(const char *path, int flags, ...) {
    va_list rest;
    va_start(rest, flags);
    const unsigned mode = va_arg(rest, unsigned);
    va_end(rest);
    if (!std::string(path).starts_with("/dev/nv"))
        return static_cast<int>(syscall(SYS_openat, AT_FDCWD, path, flags, mode));

    const int file = driver() ? driver()->open_device(path) : -1;
    if (file < 0) errno = ENOENT;
    return file;
}

int access(const char *path, int mode) {
    if (!std::string(path).starts_with("/dev/nv"))
        return static_cast<int>(syscall(SYS_faccessat, AT_FDCWD, path, mode));
    if (driver() && driver()->has_device(path)) return 0;
    errno = ENOENT;
    return -1;
}

int close(int file) {
    if (!is_in_driver(file)) return static_cast<int>(syscall(SYS_close, file));
    if (file > kLastRealFile) driver()->close_device(file); // The test closes the others.
    return 0;
}

int ioctl(int file, unsigned long request, ...) {
    va_list rest;
    va_start(rest, request);
    void *arguments = va_arg(rest, void *);
    va_end(rest);
    if (!is_in_driver(file)) return static_cast<int>(syscall(SYS_ioctl, file, request, arguments));
    return driver()->driver_call(file, request, arguments);
}

void *mmap(void *address, size_t size, int protection, int flags, int file, off_t offset) {
    if (!is_in_driver(file))
        return reinterpret_cast<void *>(syscall(SYS_mmap, address, size, protection, flags, file, offset));
    void *mapped = driver()->map(file, size);
    if (!mapped) return MAP_FAILED;
    mappings().add(mapped);
    return mapped;
}

int munmap(void *address, size_t size) {
    if (!driver() || !mappings().remove(address))
        return static_cast<int>(syscall(SYS_munmap, address, size));
    driver()->unmap(address, size);
    return 0;
}

ssize_t readlink(const char *path, char *buffer, size_t size) {
    int file = -1;
    if (std::sscanf(path, "/proc/self/fd/%d", &file) != 1 || !is_in_driver(file))
        return syscall(SYS_readlinkat, AT_FDCWD, path, buffer, size);
    return static_cast<ssize_t>(driver()->path_of(file).copy(buffer, size));
}

} // extern "C"
#pragma GCC visibility pop

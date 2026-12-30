/* Stands in for NVIDIA's kernel drivers. When this library is preloaded, a few ordinary files look like the
 * drivers' device files, and calls to them are answered here. So no test ever opens a real device file. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

static const struct {
    const char *path;
    const char *looks_like;
} files[] = {
    {"/dev/null", "/dev/nvidiactl"},
    {"/dev/zero", "/dev/nvidia-uvm"},
    {"/dev/full", "anon_inode:nvgpu-17000000.gpu-tsg0"},
};

/* Like any function of the C library, this may change errno even if it succeeds. */
ssize_t readlink(const char *restrict path, char *restrict buffer, size_t size) {
    const ssize_t length = readlinkat(AT_FDCWD, path, buffer, size);
    if (length >= 0) errno = EXDEV;
    for (size_t i = 0; i < sizeof files / sizeof files[0]; i++) {
        if (length != (ssize_t)strlen(files[i].path)) continue;
        if (memcmp(buffer, files[i].path, (size_t)length) != 0) continue;
        memcpy(buffer, files[i].looks_like, strlen(files[i].looks_like));
        return (ssize_t)strlen(files[i].looks_like);
    }
    return length;
}

/* The C library's headers can turn calls to readlink() into calls to this. */
ssize_t __readlink_chk(const char *restrict path, char *restrict buffer, size_t size, size_t buffer_size) {
    (void)buffer_size;
    return readlink(path, buffer, size);
}

/* Some containers forbid this system call. */
ssize_t process_vm_readv(pid_t process, const struct iovec *to, unsigned long to_count, const struct iovec *from,
                         unsigned long from_count, unsigned long flags) {
    if (!getenv("IN_A_CONTAINER"))
        return syscall(SYS_process_vm_readv, process, to, to_count, from, from_count, flags);
    errno = EPERM;
    return -1;
}

static int is_driver_file(int file) {
    char      link[40], path[64] = "";
    const int errno_before = errno;
    snprintf(link, sizeof link, "/proc/self/fd/%d", file);
    const ssize_t length = readlink(link, path, sizeof path - 1);
    errno                = errno_before;
    if (length <= 0) return 0;
    return strncmp(path, "/dev/nvidia", 11) == 0 || strncmp(path, "anon_inode:nvgpu", 16) == 0;
}

/* Call 0x29 fails. All others add one to the last byte of their arguments, if they have any. During call
 * 0x2f, a signal arrives. */
int ioctl(int file, unsigned long request, ...) {
    va_list rest;
    va_start(rest, request);
    unsigned char *arguments = va_arg(rest, unsigned char *);
    va_end(rest);

    if (!is_driver_file(file)) return (int)syscall(SYS_ioctl, file, request, arguments);
    if (_IOC_NR(request) == 0x29) {
        errno = EPERM;
        return -1;
    }
    if (_IOC_NR(request) == 0x2f) raise(SIGUSR2);
    const size_t size = request == 25 ? 32 : _IOC_SIZE(request);
    if (size > 0) arguments[size - 1]++;
    return 0;
}

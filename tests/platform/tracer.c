/* Another tool that hooks ioctl(). It counts the calls. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdarg.h>

int calls_seen = 0;

int ioctl(int file, unsigned long request, ...) {
    va_list rest;
    va_start(rest, request);
    void *arguments = va_arg(rest, void *);
    va_end(rest);

    calls_seen++;
    int (*next)(int, unsigned long, ...) = (int (*)(int, unsigned long, ...))dlsym(RTLD_NEXT, "ioctl");
    return next(file, request, arguments);
}

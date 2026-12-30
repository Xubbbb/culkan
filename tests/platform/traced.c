/* Makes a call, and checks that it works and that tracer.c has seen it. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <sys/ioctl.h>
#include <unistd.h>

int main(void) {
    int        ends[2], bytes = -1;
    const int *calls_seen = dlsym(RTLD_DEFAULT, "calls_seen");
    if (pipe(ends) != 0 || ioctl(ends[0], FIONREAD, &bytes) != 0 || bytes != 0) return 1;
    return calls_seen && *calls_seen == 1 ? 0 : 2;
}

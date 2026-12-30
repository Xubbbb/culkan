/* A library that makes calls. The tests load it under different names, such as libcuda.so.0, because
 * Culkan recognizes CUDA and the graphics driver by the names of their libraries. */
#include <sys/ioctl.h>
#include <unistd.h>

int call_ioctl(int file, unsigned long request, void *arguments) { return ioctl(file, request, arguments); }

int call_close(int file) { return close(file); }

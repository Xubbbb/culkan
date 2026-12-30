// A program that prints what Culkan says about it. It does not use a GPU.
#include "behind_culkan.h"
#include "culkan/culkan.h"

#include <cstdio>
#include <dlfcn.h>

int main() {
    put_behind_culkan(nullptr); // It must not find the real driver, either.

    // The program is not linked with libculkan.so, which has to be preloaded.
    void *found = dlsym(RTLD_DEFAULT, "culkan_get_status");
    if (!found) return 1;
    culkan_status_t status;
    reinterpret_cast<decltype(&culkan_get_status)>(found)(0, &status);
    std::printf("sharing %d, partition %d, mode %d, quota %u, cap %d\n", status.sharing, status.partition,
                status.mode, status.quota, status.cap);
    return 0;
}

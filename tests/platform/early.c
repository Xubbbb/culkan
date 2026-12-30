/* A library that uses the C API while it is loaded. If it is preloaded behind Culkan, that is before Culkan's
 * own start code has run. */
#define _GNU_SOURCE /* for RTLD_DEFAULT */
#include "culkan/culkan.h"

#include <dlfcn.h>
#include <stdlib.h>

__attribute__((constructor)) static void on_load(void) {
    int (*set_quota)(unsigned) = (int (*)(unsigned))dlsym(RTLD_DEFAULT, "culkan_set_quota");
    if (!set_quota || set_quota(20) != 20) abort();
}

/* The setting must still be there when the program ends. */
__attribute__((destructor)) static void at_exit(void) {
    int (*get_status)(unsigned, culkan_status_t *) =
        (int (*)(unsigned, culkan_status_t *))dlsym(RTLD_DEFAULT, "culkan_get_status");
    culkan_status_t status;
    if (get_status(0, &status) != 0 || status.partition == CULKAN_OFF || status.quota != 20) abort();
}

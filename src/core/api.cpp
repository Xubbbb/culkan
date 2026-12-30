// The functions in culkan.h.
#include "core/inside.h"
#include "core/session.h"
#include "culkan/culkan.h"

using culkan::InsideCulkan;
using culkan::session;

int culkan_set_mode(culkan_mode_t mode) {
    const InsideCulkan inside;
    return session().set_mode(mode);
}

int culkan_set_quota(unsigned tpcs) {
    const InsideCulkan inside;
    return session().set_quota(tpcs);
}

int culkan_set_cap(culkan_cap_t cap) {
    const InsideCulkan inside;
    return session().set_cap(cap);
}

int culkan_balanced_quota(unsigned tpcs) {
    const InsideCulkan inside;
    return session().balanced_quota(tpcs);
}

int culkan_get_status(unsigned gpu, culkan_status_t *status) {
    const InsideCulkan inside;
    return session().status(gpu, status);
}

const char *culkan_explain(culkan_reason_t reason) {
    switch (reason) {
    case CULKAN_NO_REASON:
        return "Nothing is wrong.";
    case CULKAN_CUDA_STARTED_FIRST:
        return "CUDA started before there was a Vulkan device to share with. Create the Vulkan "
               "device before the first CUDA context.";
    case CULKAN_GRAPHICS_UNSUITABLE:
        return "Vulkan's context is not set up in a way that lets CUDA join. Run with "
               "CULKAN_LOG=info to see why.";
    case CULKAN_GRAPHICS_CLOSED:
        return "The Vulkan device that CUDA shared with was destroyed. To share with a new one, "
               "destroy the CUDA context first, and create it again after the Vulkan device.";
    case CULKAN_DRIVER_REFUSED:
        return "NVIDIA's kernel driver rejected a step. The log says which.";
    case CULKAN_GPU_NOT_RESPONDING:
        return "The GPU has not run Culkan's commands for a second. Either a CUDA kernel takes that "
               "long, or the GPU has stopped. The kernel log says so then.";
    case CULKAN_UNKNOWN_GPU:
        return "Culkan does not support this GPU.";
    case CULKAN_UNKNOWN_DRIVER:
        return "Culkan does not support this version of NVIDIA's driver.";
    }
    return "Unknown reason.";
}

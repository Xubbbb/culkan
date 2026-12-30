/* Culkan runs CUDA and Vulkan at the same time on one NVIDIA GPU.
 *
 * Programs need no changes: start one with `culkan run ./program`. This header is for programs that
 * want to change the split while they run, or to check what Culkan is doing. Link with -lculkan.
 *
 * Every function can be called at any time and from any thread. A change is passed on to the GPU
 * without waiting until it takes effect. culkan_get_status() tells you when it has. */
#ifndef CULKAN_H
#define CULKAN_H

#include <stdint.h>

#if defined(__GNUC__)
#define CULKAN_API __attribute__((visibility("default")))
#else
#define CULKAN_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Partitioning: which TPCs CUDA may use ---------------------------------------------------- */

/* Where CUDA's work runs while the GPU also renders.
 *
 * In CULKAN_INTRA_SM, neither side has a share that it can count on. Usually graphics comes first, and that can
 * leave next to nothing for CUDA. A CUDA kernel must not use more than 47 KiB of shared memory per block there.
 * If it does, the GPU context crashes, and Vulkan's work is lost, too. */
typedef enum {
    CULKAN_INTRA_SM = 0, /* In the same SMs as graphics. The quota has no effect. */
    CULKAN_INTER_SM = 1  /* In TPCs of its own. The quota limits how many. */
} culkan_mode_t;

/* When the quota counts. */
typedef enum {
    CULKAN_CAP_BESIDE_GRAPHICS = 0, /* While there is graphics work. In between, CUDA can use every TPC. */
    CULKAN_CAP_ALWAYS          = 1  /* All the time. CUDA gets less done, but no frame has to wait
                                       until CUDA has cleared the TPCs, so there are fewer long frames. */
} culkan_cap_t;

/* Partitioning is off until the program calls culkan_set_mode() or culkan_set_quota(). Setting
 * CULKAN_QUOTA before the program starts does the same without changing the program. While it is off, CUDA
 * runs in TPCs of its own, and NVIDIA's driver decides how many (22 on an RTX 4090). */

/* Selects the mode. Returns 0, or -1 if there is no such mode. */
CULKAN_API int culkan_set_mode(culkan_mode_t mode);

/* Lets CUDA use at most `tpcs` TPCs while the GPU also renders. Quotas only work in CULKAN_INTER_SM, so
 * this selects that mode too, unless the program has selected one itself.
 *
 * Returns the quota that will be used. It can be lower than `tpcs`, because every GPC keeps at least one
 * TPC for graphics. If the program uses several GPUs, the quota applies to each of them, and the lowest
 * one is returned. */
CULKAN_API int culkan_set_quota(unsigned tpcs);

/* Selects when the quota counts. The default is CULKAN_CAP_BESIDE_GRAPHICS. Returns 0, or -1 if there is
 * no such choice. */
CULKAN_API int culkan_set_cap(culkan_cap_t cap);

/* Returns the largest balanced quota that is not above `tpcs`, or the smallest one if all are above.
 * This is for the first GPU that the program uses. Until it uses one, the function returns -1.
 *
 * A balanced quota leaves graphics the same number of TPCs in every GPC. The GPU divides rendering
 * evenly between GPCs, so with any other quota the GPC with the fewest TPCs holds up the frame. On an
 * RTX 4090 the balanced quotas are 9, 20, 31, 42 and 53. */
CULKAN_API int culkan_balanced_quota(unsigned tpcs);

/* ---- Status ----------------------------------------------------------------------------------- */

typedef enum {
    CULKAN_OFF      = 0, /* Not switched on. */
    CULKAN_WAITING  = 1, /* Switched on, and waiting for the program to start using the GPU. */
    CULKAN_ACTIVE   = 2, /* Working. */
    CULKAN_INACTIVE = 3  /* Not working, and it will not start by itself. The reason says why. */
} culkan_state_t;

typedef enum {
    CULKAN_NO_REASON = 0,
    CULKAN_CUDA_STARTED_FIRST,  /* CUDA started before there was a Vulkan device to share with. */
    CULKAN_GRAPHICS_UNSUITABLE, /* Vulkan's context is not set up in a way that lets CUDA join. */
    CULKAN_GRAPHICS_CLOSED,     /* The Vulkan device that CUDA shared with was destroyed. */
    CULKAN_DRIVER_REFUSED,      /* NVIDIA's kernel driver rejected a step. The log says which. */
    CULKAN_GPU_NOT_RESPONDING,  /* The GPU has not run Culkan's commands for a second. This goes away if it
                                   was only busy with a long CUDA kernel. */
    CULKAN_UNKNOWN_GPU,         /* Culkan does not support this GPU. */
    CULKAN_UNKNOWN_DRIVER       /* Culkan does not support this driver version. */
} culkan_reason_t;

/* Returns a sentence that explains a reason and, where possible, what to do about it. */
CULKAN_API const char *culkan_explain(culkan_reason_t reason);

typedef struct {
    char     chip[16];    /* Such as "AD102". Empty until the program uses a GPU. */
    char     address[16]; /* PCI address, such as "0000:01:00.0". On Jetson it is "igpu0". */
    uint32_t tpcs;        /* How many TPCs and GPCs the GPU has. */
    uint32_t gpcs;

    /* Sharing: does CUDA run inside the graphics context? */
    culkan_state_t  sharing;
    culkan_reason_t sharing_reason; /* Set if any CUDA context runs on its own. */
    uint32_t        channels;       /* CUDA channels inside the graphics context. */

    /* Partitioning. It is active once the GPU has confirmed the settings below. While it is off, NVIDIA's
     * driver chooses the quota. If CUDA shares the context, the mode is CULKAN_INTER_SM then, too. */
    culkan_state_t  partition;
    culkan_reason_t partition_reason;
    culkan_mode_t   mode;
    uint32_t        quota; /* 0 until the program sets one. NVIDIA's own quota applies until then. */
    culkan_cap_t    cap;
} culkan_status_t;

/* Describes one GPU. GPUs are numbered from 0, in the order in which the program first used them.
 * GPU 0 can always be asked about, even before the program uses one. Returns 0, or -1 if there is no
 * such GPU. */
CULKAN_API int culkan_get_status(unsigned gpu, culkan_status_t *status);

#ifdef __cplusplus
}
#endif

#endif /* CULKAN_H */

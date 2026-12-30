// The calls of nvgpu, NVIDIA's kernel driver for Jetson, as far as Culkan has to know them.
//
// Everything that a program creates with nvgpu is an open file: an address space, a channel group, a
// channel. The program opens the control file first, and asks it for the others. Each kind of file
// has calls of its own. Closing a file frees what it stands for, as soon as nothing else uses it.
//
// A request contains the size of its arguments, so almost no other driver has the same ones.
//
// The comments give NVIDIA's names, which can be looked up in the driver sources that NVIDIA
// publishes with Jetson Linux (nvgpu*.h and nvmap.h in include/uapi/linux).
#pragma once

#include <cstddef>
#include <cstdint>
#include <sys/ioctl.h>

namespace culkan::nvgpu {

// ---- Calls to the control file ----

constexpr const char *kControlPath = "/dev/nvgpu/igpu0/ctrl";

// The GPU is part of the processor, so it has no address on the PCI bus. This stands for it instead.
constexpr const char *kGpuAddress = "igpu0";

// NVGPU_GPU_IOCTL_GET_CHARACTERISTICS: describes the GPU.
struct DescribeGpuArgs {
    uint64_t size;   // of the buffer. The driver writes no more than fits.
    uint64_t buffer; // the address of a GpuDescription
};
constexpr uint32_t kDescribeGpu = _IOWR('G', 5, DescribeGpuArgs);
static_assert(sizeof(DescribeGpuArgs) == 16);

// The start of nvgpu_gpu_characteristics. The rest is of no use here.
struct GpuDescription {
    uint32_t architecture;
    uint32_t implementation;
    uint32_t revision;
    uint32_t gpcs; // those that work
    uint32_t others[6];
    uint32_t tpcs_per_gpc; // working or not
    uint32_t more_others[9];
    uint32_t compute_type; // the type of the objects that run compute work on this GPU
    uint32_t another;
};
static_assert(sizeof(GpuDescription) == 88 && offsetof(GpuDescription, compute_type) == 80);
static_assert(offsetof(GpuDescription, gpcs) == 12 && offsetof(GpuDescription, tpcs_per_gpc) == 40);

// NVGPU_GPU_IOCTL_GET_TPC_MASKS: says which TPCs work, with one word for each GPC. The word of a GPC
// that is not there is 0.
struct ListTpcsArgs {
    uint32_t size; // of the buffer
    uint32_t reserved;
    uint64_t buffer; // the address of the words
};
constexpr uint32_t kListTpcs = _IOWR('G', 10, ListTpcsArgs);
static_assert(sizeof(ListTpcsArgs) == 16);

// NVGPU_GPU_IOCTL_ALLOC_AS: creates an address space.
struct CreateAddressSpaceArgs {
    uint32_t big_page_size;
    int32_t  file; // the new address space
    uint32_t flags;
    uint32_t reserved;
    uint64_t range[3];
    uint32_t padding[6];
};
constexpr uint32_t kCreateAddressSpace = _IOWR('G', 8, CreateAddressSpaceArgs);
static_assert(sizeof(CreateAddressSpaceArgs) == 64);

// NVGPU_GPU_IOCTL_OPEN_TSG: creates a channel group.
struct CreateGroupArgs {
    int32_t  file; // the new group
    uint32_t flags;
    uint64_t others[2];
};
constexpr uint32_t kCreateGroup = _IOWR('G', 9, CreateGroupArgs);
static_assert(sizeof(CreateGroupArgs) == 24);

// NVGPU_GPU_IOCTL_OPEN_CHANNEL: creates a channel. A run list is a list of channels that the GPU works
// through. Compute and graphics share one, and copies have others.
union CreateChannelArgs {
    int32_t run_list; // before the call
    int32_t file;     // after it: the new channel
};
constexpr uint32_t kCreateChannel = _IOWR('G', 11, CreateChannelArgs);
static_assert(sizeof(CreateChannelArgs) == 4);

// ---- Calls to an address space ----

// NVGPU_AS_IOCTL_BIND_CHANNEL: selects the address space of a channel.
struct SetAddressSpaceArgs {
    int32_t channel;
};
constexpr uint32_t kSetAddressSpace = _IOWR('A', 1, SetAddressSpaceArgs);
static_assert(sizeof(SetAddressSpaceArgs) == 4);

// NVGPU_AS_IOCTL_ALLOC_SPACE: reserves addresses.
struct ReserveAddressesArgs {
    uint64_t pages;
    uint32_t page_size;
    uint32_t flags;
    uint64_t address;
    uint32_t padding[2];
};
constexpr uint32_t kReserveAddresses = _IOWR('A', 6, ReserveAddressesArgs);
static_assert(sizeof(ReserveAddressesArgs) == 32);

// NVGPU_AS_IOCTL_FREE_SPACE: gives them back. What is mapped there is unmapped.
struct ReleaseAddressesArgs {
    uint64_t address;
    uint64_t pages;
    uint32_t page_size;
    uint32_t padding[3];
};
constexpr uint32_t kReleaseAddresses = _IOWR('A', 3, ReleaseAddressesArgs);
static_assert(sizeof(ReleaseAddressesArgs) == 32);

// NVGPU_AS_IOCTL_MAP_BUFFER_EX: lets the GPU use some memory.
struct MapOnGpuArgs {
    uint32_t flags;
    int16_t  compressed_kind;
    int16_t  kind;
    int32_t  memory; // a file
    uint32_t page_size;
    uint64_t offset;
    uint64_t size;    // 0 stands for all of it
    uint64_t address; // Without kAtThisAddress, the driver chooses one.
};
constexpr uint32_t kMapOnGpu = _IOWR('A', 7, MapOnGpuArgs);
static_assert(sizeof(MapOnGpuArgs) == 40 && offsetof(MapOnGpuArgs, address) == 32);

// A flag for both. The addresses have to be reserved before something is mapped there.
constexpr uint32_t kAtThisAddress = 1u << 0; // NVGPU_AS_..._FLAGS_FIXED_OFFSET

constexpr int16_t kNotCompressed = -1; // NV_KIND_INVALID
constexpr int16_t kPlain         = 0;  // memory without a special layout

// NVGPU_AS_IOCTL_UNMAP_BUFFER
struct UnmapOnGpuArgs {
    uint64_t address;
};
constexpr uint32_t kUnmapOnGpu = _IOWR('A', 5, UnmapOnGpuArgs);
static_assert(sizeof(UnmapOnGpuArgs) == 8);

// ---- Calls to a channel group ----

// NVGPU_TSG_IOCTL_CREATE_SUBCONTEXT: creates a subcontext in the group. Its channels must all use the
// given address space.
struct CreateSubcontextArgs {
    uint32_t type;
    int32_t  address_space;
    uint32_t subcontext; // after the call
    uint32_t reserved;
};
constexpr uint32_t kCreateSubcontext = _IOWR('T', 18, CreateSubcontextArgs);
static_assert(sizeof(CreateSubcontextArgs) == 16);

constexpr uint32_t kAsyncSubcontext = 1; // NVGPU_TSG_SUBCONTEXT_TYPE_ASYNC, for compute work

// Graphics always runs in the first subcontext. The GPU takes commands for the others from a second
// hardware queue, which is why their work can run beside it.
constexpr uint32_t kGraphicsSubcontext = 0;

// NVGPU_TSG_IOCTL_DELETE_SUBCONTEXT
struct DeleteSubcontextArgs {
    uint32_t subcontext;
    uint32_t reserved;
};
constexpr uint32_t kDeleteSubcontext = _IOW('T', 19, DeleteSubcontextArgs);
static_assert(sizeof(DeleteSubcontextArgs) == 8);

// NVGPU_TSG_IOCTL_BIND_CHANNEL_EX: puts a channel into the group.
struct AddChannelArgs {
    int32_t  channel;
    uint32_t subcontext;
    uint8_t  reserved[16];
};
constexpr uint32_t kAddChannel = _IOWR('T', 11, AddChannelArgs);
static_assert(sizeof(AddChannelArgs) == 24);

// NVGPU_TSG_IOCTL_UNBIND_CHANNEL: takes a channel out of the group. It cannot be used after that.
using RemoveChannelArgs           = int32_t; // the channel
constexpr uint32_t kRemoveChannel = _IOW('T', 2, RemoveChannelArgs);

// How the group uses the GPU's cache: NVGPU_TSG_IOCTL_SET_L2_MAX_WAYS_EVICT_LAST, the same with GET,
// and NVGPU_TSG_IOCTL_SET_L2_SECTOR_PROMOTION.
struct CacheArgs {
    uint32_t value;
    uint32_t reserved;
};
constexpr uint32_t kSetCacheWays      = _IOW('T', 13, CacheArgs);
constexpr uint32_t kGetCacheWays      = _IOR('T', 14, CacheArgs);
constexpr uint32_t kSetCachePromotion = _IOW('T', 15, CacheArgs);
static_assert(sizeof(CacheArgs) == 8);

// ---- Calls to a channel ----

// NVGPU_IOCTL_CHANNEL_WDT: switches the watchdog on or off. If a channel makes no progress for a few
// seconds, the watchdog resets its whole group.
struct SetWatchdogArgs {
    uint32_t flags;
    uint32_t milliseconds;
};
constexpr uint32_t kSetWatchdog = _IOW('H', 119, SetWatchdogArgs);
static_assert(sizeof(SetWatchdogArgs) == 8);

constexpr uint32_t kWatchdogOff = 1; // NVGPU_IOCTL_CHANNEL_DISABLE_WDT

// NVGPU_IOCTL_CHANNEL_SETUP_BIND: creates the ring buffer of the channel, and starts it.
struct StartChannelArgs {
    uint32_t ring_entries; // a power of two
    uint32_t others[25];   // all 0: the driver manages the ring
};
constexpr uint32_t kStartChannel = _IOWR('H', 128, StartChannelArgs);
static_assert(sizeof(StartChannelArgs) == 104);

// NVGPU_IOCTL_CHANNEL_ALLOC_OBJ_CTX: creates an object that runs work, such as a compute object.
struct CreateObjectArgs {
    uint32_t type;
    uint32_t flags;
    uint64_t number;
};
constexpr uint32_t kCreateObject = _IOWR('H', 108, CreateObjectArgs);
static_assert(sizeof(CreateObjectArgs) == 16);

// NVGPU_IOCTL_CHANNEL_ZCULL_BIND: gives the context a buffer for depth-culling data (zcull).
struct SetDepthCullingArgs {
    uint64_t address;
    uint32_t mode;
    uint32_t padding;
};
constexpr uint32_t kSetDepthCulling = _IOWR('H', 110, SetDepthCullingArgs);
static_assert(sizeof(SetDepthCullingArgs) == 16);

constexpr uint32_t kDropDepthCulling = 1; // NVGPU_ZCULL_MODE_NO_CTXSW: the GPU does not save the data

// NVGPU_IOCTL_CHANNEL_SET_PREEMPTION_MODE: selects how the work of the context can be interrupted.
struct SetInterruptionArgs {
    uint32_t graphics;
    uint32_t compute;
};
constexpr uint32_t kSetInterruption = _IOW('H', 122, SetInterruptionArgs);
static_assert(sizeof(SetInterruptionArgs) == 8);

// NVGPU_IOCTL_CHANNEL_SUBMIT_GPFIFO: gives commands to the GPU. `entries` is the address of an array
// of uint64_t. Each says where some commands are, in the GPU's own format.
struct SubmitArgs {
    uint64_t entries;
    uint32_t count;
    uint32_t flags;
    uint32_t fence[2];
};
constexpr uint32_t kSubmit = _IOWR('H', 107, SubmitArgs);
static_assert(sizeof(SubmitArgs) == 24);

// Without this flag, the driver keeps all memory of the address space until the commands have run. A
// program that unmaps some of it has to wait then. NVGPU_SUBMIT_GPFIFO_FLAGS_SKIP_BUFFER_REFCOUNTING
constexpr uint32_t kDoNotKeepMemory = 1u << 5;

// ---- Calls to nvmap ----
//
// This is Jetson's driver for memory that the GPU can use. It has numbers for pieces of memory, and
// turns them into files that other drivers accept.

constexpr const char *kMemoryPath = "/dev/nvmap";

// NVMAP_IOC_CREATE makes a new number from a size, and NVMAP_IOC_GET_FD makes a file from a number.
struct MemoryArgs {
    union {
        uint32_t size;
        int32_t  file;
    };
    uint32_t number;
};
constexpr uint32_t kCreateMemory = _IOWR('N', 0, MemoryArgs);
constexpr uint32_t kExportMemory = _IOWR('N', 15, MemoryArgs);
static_assert(sizeof(MemoryArgs) == 8);

// NVMAP_IOC_ALLOC: allocates the memory for a number. Older versions of nvmap do not have the last field.
// Each one only accepts the request with its own size of the arguments, and writes a warning to the kernel log
// if it gets another.
struct AllocateMemoryArgs {
    uint32_t number;
    uint32_t heaps;
    uint32_t flags;
    uint32_t alignment;
    int32_t  numa_node;
};
constexpr uint32_t kAllocateMemory = _IOC(_IOC_WRITE, 'N', 3, offsetof(AllocateMemoryArgs, numa_node));
constexpr uint32_t kAllocateMemoryOnNode = _IOC(_IOC_WRITE, 'N', 3, sizeof(AllocateMemoryArgs));
static_assert(offsetof(AllocateMemoryArgs, numa_node) == 16 && sizeof(AllocateMemoryArgs) == 20);

constexpr int32_t kAnyNode = -1; // NUMA_NO_NODE

constexpr uint32_t kOrdinaryMemory = 1u << 30; // NVMAP_HEAP_IOVMM
constexpr uint32_t kWriteCombined  = 1;        // NVMAP_HANDLE_WRITE_COMBINE: past the CPU's caches


// The upper half of the flags says who allocates the memory. nvmap writes a warning to the kernel log if nobody
// does. This is what Vulkan's driver uses.
constexpr uint32_t kTagOfVulkan = 0x0800u << 16;

// NVMAP_IOC_FREE: gives up a number. It is the argument itself, instead of a pointer to it. The memory
// stays until nobody uses it any more.
constexpr uint32_t kFreeMemory = _IO('N', 4);

} // namespace culkan::nvgpu

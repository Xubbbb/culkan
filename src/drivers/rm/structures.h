// The calls of NVIDIA's kernel driver for desktop and server GPUs, as far as Culkan has to know
// them.
//
// The driver has two parts. The resource manager (RM, /dev/nvidiactl) creates everything a program
// uses on the GPU. nvidia-uvm (/dev/nvidia-uvm) looks after the address spaces of CUDA.
//
// RM calls everything it creates an object: a device, a channel, a piece of memory. A library that
// uses the driver first creates a client, and then its other objects below that. It refers to an
// object by a number, the handle, which only means something together with the client. Freeing an
// object also frees everything below it.
//
// The comments give NVIDIA's names, which can be looked up in the public sources of the driver
// (open-gpu-kernel-modules).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace culkan::rm {

using Handle = uint32_t;

// ---- Driver versions ----
//
// Most of these structures are the same in all versions that Culkan supports. Five are not. They are
// described twice, and the name of the older one says when it changed.

// Such as {610, 43, 2}.
using Version = std::array<unsigned, 3>;

constexpr Version kOldestVersion = {535};
constexpr Version kNewestVersion = {610, UINT32_MAX};

// ---- Calls to RM ----

constexpr const char *kRmPath = "/dev/nvidiactl";

// These are ioctl() requests of type 'F', which also contain the number of the call and the size of
// its arguments. Whether a call succeeded is in `status`, where 0 means yes. The result of ioctl()
// only says whether the driver could read the arguments.

// NV_ESC_RM_FREE, NVOS00_PARAMETERS: frees an object and everything below it.
struct FreeArgs {
    static constexpr unsigned kNumber = 0x29;

    Handle   client;
    Handle   parent;
    Handle   object;
    uint32_t status;
};
static_assert(sizeof(FreeArgs) == 16);

// NV_ESC_RM_CONTROL, NVOS54_PARAMETERS: gives a command to an object, or asks it something.
struct ControlArgs {
    static constexpr unsigned kNumber = 0x2a;

    Handle   client;
    Handle   object;
    uint32_t command;
    uint32_t flags;
    void    *parameters; // depends on the command
    uint32_t parameters_size;
    uint32_t status;
};
static_assert(sizeof(ControlArgs) == 32);

// NV_ESC_RM_ALLOC, NVOS64_PARAMETERS: creates an object below `parent`.
struct CreateArgs {
    static constexpr unsigned kNumber = 0x2b;

    Handle   client;
    Handle   parent;
    Handle   object; // the new handle. If it is 0, the driver chooses one.
    uint32_t type;   // NVIDIA calls this the class
    void    *parameters; // depends on the type
    void    *rights;
    uint32_t parameters_size; // CUDA and Vulkan leave this at 0, because the driver knows it anyway
    uint32_t flags;
    uint32_t status;
};
static_assert(sizeof(CreateArgs) == 48);

// NV_ESC_RM_DUP_OBJECT, NVOS55_PARAMETERS: gives an object a second handle in another client. The
// object lives until both are freed.
struct DuplicateArgs {
    static constexpr unsigned kNumber = 0x34;

    Handle   client; // the one that gets the new handle
    Handle   parent;
    Handle   object; // the new handle. If it is 0, the driver chooses one.
    Handle   from_client;
    Handle   from_object;
    uint32_t flags;
    uint32_t status;
};
static_assert(sizeof(DuplicateArgs) == 28);

// NV_ESC_RM_VID_HEAP_CONTROL, NVOS32_PARAMETERS: allocates memory. Vulkan also reserves its GPU
// addresses with it.
struct AllocateMemoryArgs {
    static constexpr unsigned kNumber = 0x4a;

    Handle   client;
    Handle   parent;
    uint32_t function; // everything from `owner` on depends on this
    Handle   address_space;
    int16_t  heap;
    uint32_t status;
    uint64_t total;
    uint64_t available;

    // These are for kAllocateBySize.
    uint32_t owner; // a tag that the library puts on its memory
    Handle   memory;
    uint32_t type;
    uint32_t flags;
    uint32_t attributes;
    uint32_t format;
    uint32_t compression;
    uint32_t depth_culling;
    uint32_t stride;
    uint32_t width;
    uint32_t height;
    uint64_t size; // as asked for before the call, and as allocated after it
    uint64_t others[11];
};
static_assert(sizeof(AllocateMemoryArgs) == 184 && offsetof(AllocateMemoryArgs, size) == 88);

constexpr uint32_t kAllocateBySize   = 2;           // NVOS32_FUNCTION_ALLOC_SIZE
constexpr uint32_t kOwnerIsGraphics  = 0x474c0000;  // "GL", which Vulkan's driver uses too
constexpr uint32_t kOnlyReserve      = 1u << 19;    // in the flags: addresses without memory
constexpr uint32_t kWhereMask        = 0xfu << 25;  // in the attributes: which memory, and
constexpr uint32_t kContiguousOnGpu  = 2u << 27;    //   contiguous in the GPU's own memory

// NV_ESC_RM_MAP_MEMORY, nv_ioctl_nvos33_parameters_with_fd: lets the CPU access an object. The
// driver attaches it to `file`, which the program maps next.
struct MapForCpuArgs {
    static constexpr unsigned kNumber = 0x4e;

    Handle   client;
    Handle   parent;
    Handle   object;
    uint64_t offset;
    uint64_t size;
    uint64_t address;
    uint32_t status;
    uint32_t flags;
    int32_t  file;
};
static_assert(sizeof(MapForCpuArgs) == 56);

constexpr uint32_t kMapForWriting = 2; // NVOS33_FLAGS_ACCESS_WRITE_ONLY

// NV_ESC_RM_MAP_MEMORY_DMA, NVOS46_PARAMETERS: maps memory into an address space of the GPU.
struct MapOnGpuArgs {
    static constexpr unsigned kNumber = 0x57;

    Handle   client;
    Handle   device;
    Handle   range; // of addresses. The driver chooses one of them.
    Handle   memory;
    uint64_t offset;
    uint64_t size;
    uint32_t flags;
    uint32_t more_flags;
    uint32_t kind;
    uint64_t address; // the one that the driver chose
    uint32_t status;
};
static_assert(sizeof(MapOnGpuArgs) == 64 && offsetof(MapOnGpuArgs, address) == 48);

struct MapOnGpuArgsBefore580 {
    static constexpr unsigned kNumber = MapOnGpuArgs::kNumber;

    Handle   client;
    Handle   device;
    Handle   range;
    Handle   memory;
    uint64_t offset;
    uint64_t size;
    uint32_t flags;
    uint64_t address;
    uint32_t status;
};
static_assert(sizeof(MapOnGpuArgsBefore580) == 56 && offsetof(MapOnGpuArgsBefore580, address) == 40);

// The GPU reads the memory through the caches of the CPU, in pages of 4 KiB.
constexpr uint32_t kMapCpuCached = 1u << 4 | 1u << 8;

// NV_ESC_CARD_INFO, nv_ioctl_card_info_t: lists the GPUs that the file system knows. The result of
// ioctl() says whether it worked. The same is true for the two calls after it.
struct ListCardsArgs {
    static constexpr unsigned kNumber = 200;

    struct Card {
        uint8_t  valid;
        uint32_t pci_domain;
        uint8_t  pci_bus;
        uint8_t  pci_slot;
        uint8_t  pci_function;
        uint16_t pci_vendor;
        uint16_t pci_device;
        uint32_t id; // the driver's own number for the GPU
        uint16_t interrupt;
        uint64_t addresses[4];
        uint32_t minor; // the N in /dev/nvidia<N>
        uint8_t  name[10];
    } cards[32];
};
static_assert(sizeof(ListCardsArgs::Card) == 72 && offsetof(ListCardsArgs::Card, minor) == 56);

// NV_ESC_REGISTER_FD: says to which client's file a file of /dev/nvidia<N> belongs.
struct RegisterFileArgs {
    static constexpr unsigned kNumber = 201;

    int32_t client_file;
};

// NV_ESC_CHECK_VERSION_STR, nv_ioctl_rm_api_version_t.
struct AskVersionArgs {
    static constexpr unsigned kNumber = 210;

    uint32_t question;
    uint32_t understood;
    char     version[64];
};
static_assert(sizeof(AskVersionArgs) == 72);

constexpr uint32_t kWhichVersion = '2'; // Other values compare the version with that of a library.

// NV_ESC_IOCTL_XFER_CMD, nv_ioctl_xfer_t: contains another call, whose arguments are too large for
// ioctl().
struct WrappedArgs {
    static constexpr unsigned kNumber = 211;

    uint32_t number;
    uint32_t size;
    void    *arguments;
};
static_assert(sizeof(WrappedArgs) == 16);

// ---- What CreateArgs creates ----

constexpr uint32_t kDevice       = 0x0080; // NV01_DEVICE_0
constexpr uint32_t kSubdevice    = 0x2080; // NV20_SUBDEVICE_0, which has most of the commands
constexpr uint32_t kChannelGroup = 0xa06c; // KEPLER_CHANNEL_GROUP_A
constexpr uint32_t kSubcontext   = 0x9067; // FERMI_CONTEXT_SHARE_A
constexpr uint32_t kSystemMemory = 0x003e; // NV01_MEMORY_SYSTEM
constexpr uint32_t kAddressRange = 0x0070; // NV01_MEMORY_VIRTUAL

// NV01_ROOT, NV01_ROOT_NON_PRIV and NV01_ROOT_CLIENT.
constexpr bool is_client(uint32_t type) { return type == 0 || type == 1 || type == 0x41; }

// These have a type of their own in every generation of GPUs, such as AMPERE_CHANNEL_GPFIFO_A,
// ADA_COMPUTE_A and VOLTA_USERMODE_A. The last two digits are always the same.
constexpr bool is_channel(uint32_t type) { return (type & 0xff) == 0x6f; }
constexpr bool is_compute(uint32_t type) { return (type & 0xff) == 0xc0; }
constexpr bool is_doorbell(uint32_t type) { return (type & 0xff) == 0x61; }

// NV0080_ALLOC_PARAMETERS.
struct DeviceParameters {
    uint32_t gpu; // The driver numbers its GPUs from 0, but not like the file system.
    uint32_t others[13];
};
static_assert(sizeof(DeviceParameters) == 56);

// NV2080_ALLOC_PARAMETERS.
struct SubdeviceParameters {
    uint32_t number; // A device has more than one if several GPUs work as one (SLI).
};

// NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS.
struct ChannelGroupParameters {
    Handle   error_notifier;
    Handle   memory_error_notifier;
    Handle   address_space; // 0 if every subcontext brings its own
    uint32_t engine;
    uint8_t  is_virtual;
};
static_assert(sizeof(ChannelGroupParameters) == 20);

constexpr uint32_t kGraphicsEngine = 1; // NV2080_ENGINE_TYPE_GRAPHICS, which also runs compute work

// NV_CTXSHARE_ALLOCATION_PARAMETERS.
struct SubcontextParameters {
    Handle   address_space;
    uint32_t flags;
    uint32_t number; // the driver returns which subcontext of the group it is
};
static_assert(sizeof(SubcontextParameters) == 12);

constexpr uint32_t kAsyncSubcontext = 1; // NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_ASYNC

// NV_CHANNEL_ALLOC_PARAMS. The start is the same in all versions.
struct ChannelParametersStart {
    Handle   error_notifier;
    Handle   error_buffer;
    uint64_t ring; // the GPU address of the ring buffer, which says what to run next
    uint32_t ring_entries;
    uint32_t flags;
    Handle   subcontext;
    Handle   address_space;
};

struct ChannelParameters {
    ChannelParametersStart start;

    Handle   address_space_of_handles;
    Handle   control_memory[8]; // where the GPU looks how far the ring is filled (USERD)
    uint64_t control_offset[8];
    uint32_t engine;
};
static_assert(offsetof(ChannelParameters, control_memory) == 36 &&
              offsetof(ChannelParameters, control_offset) == 72 &&
              offsetof(ChannelParameters, engine) == 136);

struct ChannelParametersBefore610 {
    ChannelParametersStart start;

    Handle   control_memory[8];
    uint64_t control_offset[8];
    uint32_t engine;
};
static_assert(offsetof(ChannelParametersBefore610, control_memory) == 32 &&
              offsetof(ChannelParametersBefore610, control_offset) == 64 &&
              offsetof(ChannelParametersBefore610, engine) == 128);

// Flags of a channel. The GPU has two hardware queues for each group, and can run a channel on the
// second one at the same time as graphics on the first. Vulkan's async compute channels have both of
// the first two flags.
constexpr uint32_t kSecondQueue  = 1u << 4;  // NVOS04_FLAGS_GROUP_CHANNEL_RUNQUEUE_ONE
constexpr uint32_t kOnlyCompute  = 1u << 28; // NVOS04_FLAGS_GROUP_CHANNEL_THREAD_ONE
constexpr uint32_t kStartLater   = 1u << 6;  // NVOS04_FLAGS_DELAY_CHANNEL_SCHEDULING_TRUE
constexpr uint32_t kAsyncCompute = kSecondQueue | kOnlyCompute;

// NV_MEMORY_ALLOCATION_PARAMS. Culkan leaves everything after `size` at 0.
struct SystemMemoryParameters {
    uint32_t owner;
    uint32_t type;
    uint32_t flags;
    uint32_t width;
    uint32_t height;
    int32_t  pitch;
    uint32_t attributes;
    uint32_t more_attributes;
    uint32_t format;
    uint32_t compression;
    uint32_t depth_culling;
    uint64_t lowest_address;
    uint64_t highest_address;
    uint64_t size;
};
static_assert(offsetof(SystemMemoryParameters, size) == 64);

// Contiguous system memory in pages of 4 KiB, which the CPU caches and the GPU does not.
constexpr uint32_t kCpuCachedMemory = 1u << 23 | 1u << 25 | 2u << 27 | 1u << 29;
constexpr uint32_t kNotGpuCached    = 2u << 2;

// NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS. With zeros for both addresses, it covers all of them.
struct AddressRangeParameters {
    uint64_t lowest_address;
    uint64_t highest_address;
    Handle   address_space;
};
static_assert(sizeof(AddressRangeParameters) == 24);

// ---- What ControlArgs commands ----
//
// The driver rejects a command if the size of its parameters is not exactly what it expects.

// NVA06C_CTRL_CMD_GPFIFO_SCHEDULE and NVA06F_CTRL_CMD_GPFIFO_SCHEDULE: start or stop a whole channel
// group, or one channel. Both have the same parameters.
constexpr uint32_t kScheduleGroup   = 0xa06c0101;
constexpr uint32_t kScheduleChannel = 0xa06f0103;

struct ScheduleParameters {
    uint8_t enable;
    uint8_t skip_submit;
    uint8_t skip_enable;
};
struct ScheduleParametersBefore575 {
    uint8_t enable;
    uint8_t skip_submit;
};
static_assert(sizeof(ScheduleParameters) == 3 && sizeof(ScheduleParametersBefore575) == 2);

// NVA06F_CTRL_CMD_BIND: selects the engine of a channel. The parameter is its number.
constexpr uint32_t kSelectEngine = 0xa06f0104;

// NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN: returns the number that rings the doorbell for a
// channel.
constexpr uint32_t kGetDoorbellNumber = 0xc36f0108;

// The driver changes a graphics context with commands that begin like this (NV2080_CTRL_CMD_GR_...).
constexpr bool changes_context(uint32_t command) { return (command & 0xffffff00) == 0x20801200; }

// NV2080_CTRL_CMD_GR_CTXSW_ZCULL_BIND: says what happens to the depth-culling data of a channel's
// context when the GPU switches to another one.
constexpr uint32_t kSetDepthCulling = 0x20801208;

struct DepthCullingParameters {
    Handle   client;
    Handle   channel;
    uint64_t address; // where to save it
    uint32_t mode;
};
static_assert(sizeof(DepthCullingParameters) == 24);

constexpr uint32_t kDropDepthCulling = 1; // NV2080_CTRL_CTXSW_ZCULL_MODE_NO_CTXSW
constexpr uint32_t kSaveDepthCulling = 2; // NV2080_CTRL_CTXSW_ZCULL_MODE_SEPARATE_BUFFER

// NV2080_CTRL_CMD_GR_SET_CTXSW_PREEMPTION_MODE: selects how the GPU can interrupt a context.
constexpr uint32_t kSetInterruption = 0x20801210;

struct InterruptionParameters {
    uint32_t flags;
    Handle   channel; // or channel group
    uint32_t graphics_mode;
    uint32_t compute_mode;
    uint32_t route_flags;
    uint64_t route;
};
static_assert(sizeof(InterruptionParameters) == 32);

// NV2080_CTRL_CMD_MC_GET_ARCH_INFO: which chip is it?
constexpr uint32_t kGetChip = 0x20801701;

struct ChipParameters {
    uint32_t architecture;
    uint32_t implementation;
    uint32_t revision;
    uint8_t  subrevision;
};
static_assert(sizeof(ChipParameters) == 16);

// NV2080_CTRL_CMD_GR_GET_GPC_MASK and NV2080_CTRL_CMD_GR_GET_TPC_MASK: which GPCs are there, and
// which TPCs does one of them have?
constexpr uint32_t kGetGpcs = 0x2080122a;
constexpr uint32_t kGetTpcs = 0x2080122b;

struct GpcsParameters {
    uint32_t route_flags;
    uint64_t route;
    uint32_t gpcs; // one bit for each
};
struct TpcsParameters {
    uint32_t route_flags;
    uint64_t route;
    uint32_t gpc;
    uint32_t tpcs; // one bit for each
};
static_assert(sizeof(GpcsParameters) == 24 && sizeof(TpcsParameters) == 24);

// NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2: which number does the GPU with this id have in
// DeviceParameters?
constexpr uint32_t kGetGpuNumber = 0x205;

struct GpuNumberParameters {
    uint32_t id;
    uint32_t flags;
    uint32_t gpu;
    uint32_t subdevice;
    uint32_t others[4];
};
static_assert(sizeof(GpuNumberParameters) == 32);

// ---- Calls to nvidia-uvm ----
//
// Their requests are small numbers, which mean something else for other files. So a call is only one
// of these if its file has this path.
constexpr const char *kUvmPath = "/dev/nvidia-uvm";

using GpuUuid = std::array<uint8_t, 16>;

// CUDA hands an address space over to nvidia-uvm. RM cannot map anything into it from then on.
struct RegisterAddressSpaceArgs {
    static constexpr unsigned long kRequest = 25; // UVM_REGISTER_GPU_VASPACE

    GpuUuid  gpu;
    int32_t  client_file;
    Handle   client;
    Handle   address_space;
    uint32_t status;
};
static_assert(sizeof(RegisterAddressSpaceArgs) == 32);

// CUDA takes it back. The driver then drops everything that is mapped in it.
struct UnregisterAddressSpaceArgs {
    static constexpr unsigned long kRequest = 26; // UVM_UNREGISTER_GPU_VASPACE

    GpuUuid  gpu;
    uint32_t status;
};
static_assert(sizeof(UnregisterAddressSpaceArgs) == 20);

// These three reserve a range of addresses, map RM's memory there, and give the range back.
struct ReserveRangeArgs {
    static constexpr unsigned long kRequest = 73; // UVM_CREATE_EXTERNAL_RANGE

    uint64_t address;
    uint64_t size;
    uint32_t status;
};
static_assert(sizeof(ReserveRangeArgs) == 24);

template <size_t kMostGpus>
struct MapIntoRangeArgsFor {
    static constexpr unsigned long kRequest = 33; // UVM_MAP_EXTERNAL_ALLOCATION

    uint64_t address;
    uint64_t size;
    uint64_t offset;
    struct {
        GpuUuid  gpu;
        uint32_t kind[5]; // of the mapping. With zeros, the GPU can read and write.
    } gpus[kMostGpus];
    uint64_t gpu_count;
    int32_t  client_file;
    Handle   client;
    Handle   memory;
    uint32_t status;
};
using MapIntoRangeArgs          = MapIntoRangeArgsFor<256>;
using MapIntoRangeArgsBefore550 = MapIntoRangeArgsFor<32>;
static_assert(sizeof(MapIntoRangeArgs) == 9264 && sizeof(MapIntoRangeArgsBefore550) == 1200);

// The first versions of 550 still had the old one.
constexpr Version kMapIntoRangeChanged = {550, 40, 53};

struct FreeRangeArgs {
    static constexpr unsigned long kRequest = 34; // UVM_FREE

    uint64_t address;
    uint32_t status;
};
struct FreeRangeArgsBefore590 {
    static constexpr unsigned long kRequest = FreeRangeArgs::kRequest;

    uint64_t address;
    uint64_t size;
    uint32_t status;
};
static_assert(sizeof(FreeRangeArgs) == 16 && sizeof(FreeRangeArgsBefore590) == 24);

} // namespace culkan::rm

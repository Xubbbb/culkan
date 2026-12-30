#include "culkan-record/calls.h"

#include "drivers/nvgpu/structures.h"
#include "drivers/rm/structures.h"

#include <cerrno>
#include <cstddef>
#include <cstring>
#include <sys/ioctl.h>
#include <sys/uio.h>
#include <unistd.h>

namespace culkan::record {
namespace {

using Bytes = std::vector<uint8_t>;

// Jetson's driver returns most of its files from other calls. Those have no path, but Linux shows a name.
bool is_nvgpu_file(std::string_view path) {
    return path.starts_with("/dev/nvgpu/") || path.starts_with("anon_inode:nvgpu-") ||
           path.starts_with("anon_inode:nvhost-");
}

// Copies memory of this process. A wrong address gives fewer bytes instead of a crash.
Bytes copy(const void *address, size_t size) {
    Bytes         bytes(size);
    const iovec   to{bytes.data(), size};
    const iovec   from{const_cast<void *>(address), size};
    const ssize_t copied = process_vm_readv(getpid(), &to, 1, &from, 1, 0);
    if (copied >= 0) bytes.resize(static_cast<size_t>(copied));
    else if (errno == EFAULT) bytes.clear();
    else std::memcpy(bytes.data(), address, size); // Some containers forbid the system call.
    return bytes;
}

// ---- The memory of a call: the arguments, and what they point to ----

void add(std::vector<Memory> &memory, int pointer_at, const void *address, size_t size) {
    constexpr size_t kMuchTooLarge = 1 << 20; // If a size makes no sense, do not trust it.
    if (!address || size >= kMuchTooLarge) return;
    const Bytes bytes = copy(address, size);
    if (!bytes.empty()) memory.push_back({pointer_at, address, bytes, {}});
}

std::vector<Memory> copy_arguments(const void *arguments, size_t size) {
    std::vector<Memory> memory;
    add(memory, -1, arguments, size);
    return memory;
}

// One field of the arguments, or 0 if there are none.
template <typename Field> Field argument(const std::vector<Memory> &memory, size_t at) {
    Field value{};
    if (!memory.empty() && at + sizeof value <= memory[0].bytes.size())
        std::memcpy(&value, &memory[0].bytes[at], sizeof value);
    return value;
}

// Adds what the pointer at `pointer_at` points to.
void add_pointed(std::vector<Memory> &memory, size_t pointer_at, size_t size) {
    add(memory, static_cast<int>(pointer_at), argument<const void *>(memory, pointer_at), size);
}

// ---- The driver for desktop and server GPUs ----

// How large the parameters of a new object are. The call does not say it.
size_t parameters_size(uint32_t type) {
    // This is the size in driver 610. Older drivers use up to 16 bytes less.
    if (rm::is_channel(type)) return 376;
    switch (type) {
    case rm::kDevice: return sizeof(rm::DeviceParameters);
    case rm::kSubdevice: return sizeof(rm::SubdeviceParameters);
    case rm::kChannelGroup: return sizeof(rm::ChannelGroupParameters);
    case rm::kSubcontext: return sizeof(rm::SubcontextParameters);
    default: return 0; // Culkan does not look at others.
    }
}

// Does this command change how a channel or a channel group runs?
bool has_interesting_parameters(uint32_t command) {
    return command == rm::kSetDepthCulling || command == rm::kSetInterruption ||
           command == rm::kScheduleGroup;
}

std::vector<Memory> copy_rm_call(unsigned long request, const void *arguments) {
    if (_IOC_TYPE(request) != 'F') return {};
    std::vector<Memory> memory = copy_arguments(arguments, _IOC_SIZE(request));
    switch (_IOC_NR(request)) {
    case rm::FreeArgs::kNumber:
    case rm::DuplicateArgs::kNumber:
    case rm::AllocateMemoryArgs::kNumber:
    case rm::MapOnGpuArgs::kNumber: return memory;
    case rm::CreateArgs::kNumber: {
        const auto type = argument<uint32_t>(memory, offsetof(rm::CreateArgs, type));
        add_pointed(memory, offsetof(rm::CreateArgs, parameters), parameters_size(type));
        return memory;
    }
    case rm::ControlArgs::kNumber: {
        const auto command = argument<uint32_t>(memory, offsetof(rm::ControlArgs, command));
        const auto size    = argument<uint32_t>(memory, offsetof(rm::ControlArgs, parameters_size));
        if (has_interesting_parameters(command))
            add_pointed(memory, offsetof(rm::ControlArgs, parameters), size);
        return memory;
    }
    default: return {};
    }
}

std::vector<Memory> copy_uvm_call(unsigned long request, const void *arguments) {
    size_t size = 0; // The requests are plain numbers, which do not contain it.
    if (request == rm::RegisterAddressSpaceArgs::kRequest) size = sizeof(rm::RegisterAddressSpaceArgs);
    if (request == rm::UnregisterAddressSpaceArgs::kRequest) size = sizeof(rm::UnregisterAddressSpaceArgs);
    std::vector<Memory> memory = copy_arguments(arguments, size);
    for (Memory &m : memory) m.id = {.at = 0, .size = sizeof(rm::GpuUuid)}; // Both start with it.
    return memory;
}

// ---- Jetson's driver ----

// The calls whose arguments point to an array. Those about clocks, debugging and the metadata of buffers are
// not in here, because Culkan has nothing to do with them.
struct ArrayArgument {
    unsigned char type; // These two are part of the request.
    unsigned      number;
    size_t        pointer_at;
    size_t        count_at;
    size_t        item_size;
};
constexpr ArrayArgument kArrayArguments[] = {
    {'G', 5, 8, 0, 1},    // GET_CHARACTERISTICS
    {'G', 10, 8, 0, 1},   // GET_TPC_MASKS
    {'G', 26, 8, 0, 1},   // GET_ENGINE_INFO
    {'G', 38, 8, 0, 1},   // GET_FBP_L2_MASKS
    {'G', 40, 8, 0, 4},   // SET_DETERMINISTIC_OPTS
    {'G', 43, 8, 0, 1},   // GET_GPC_LOCAL_TO_PHYSICAL_MAP
    {'G', 44, 8, 0, 1},   // GET_GPC_LOCAL_TO_LOGICAL_MAP
    {'A', 8, 0, 8, 1},    // GET_VA_REGIONS
    {'A', 11, 0, 16, 8},  // MAP_BUFFER_BATCH, the buffers to unmap
    {'A', 11, 8, 20, 40}, // and those to map
    {'A', 14, 0, 8, 40},  // REMAP
    {'H', 107, 0, 8, 8},  // SUBMIT_GPFIFO
};

std::vector<Memory> copy_nvgpu_call(unsigned long request, const void *arguments) {
    std::vector<Memory> memory = copy_arguments(arguments, _IOC_SIZE(request));
    for (const ArrayArgument &array : kArrayArguments) {
        if (_IOC_TYPE(request) != array.type || _IOC_NR(request) != array.number) continue;
        const size_t count = argument<uint32_t>(memory, array.count_at);
        add_pointed(memory, array.pointer_at, count * array.item_size);
    }

    const bool characteristics = _IOC_TYPE(request) == 'G' && _IOC_NR(request) == 5;
    if (characteristics && memory.size() > 1) memory[1].id = {.at = 280, .size = 8}; // per_device_identifier
    return memory;
}

} // namespace

bool is_driver_file(std::string_view path) { return path.starts_with("/dev/nvidia") || is_nvgpu_file(path); }

std::vector<Memory> copy_memory(std::string_view path, unsigned long request, const void *arguments) {
    if (is_nvgpu_file(path)) return copy_nvgpu_call(request, arguments);
    if (path == rm::kUvmPath) return copy_uvm_call(request, arguments);
    return copy_rm_call(request, arguments);
}

std::vector<Memory> copy_again(const std::vector<Memory> &memory) {
    std::vector<Memory> now = memory;
    for (Memory &m : now) m.bytes = copy(m.address, m.bytes.size());
    return now;
}

size_t size_of_mapped_file(std::string_view path, unsigned long request, const void *arguments) {
    if (!is_nvgpu_file(path) || request != nvgpu::kMapOnGpu) return 0;
    const std::vector<Memory> memory = copy_arguments(arguments, _IOC_SIZE(request));
    const int                 file   = argument<int32_t>(memory, offsetof(nvgpu::MapOnGpuArgs, memory));
    const off_t               size   = lseek(file, 0, SEEK_END); // For such a file, this changes nothing.
    return size < 0 ? 0 : static_cast<size_t>(size);
}

} // namespace culkan::record

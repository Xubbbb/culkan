#include "drivers/nvgpu/calls.h"

#include "core/log.h"
#include "platform/platform.h"

#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <thread>

namespace culkan::nvgpu {
namespace {

uint64_t address_of(const void *pointer) { return reinterpret_cast<uintptr_t>(pointer); }

// Writes a refusal to the log. This has to come right after the call, because the reason is in errno.
bool accepted(bool success, const char *what) {
    if (!success) log_error("NVIDIA's driver refused to %s (%s)", what, std::strerror(errno));
    return success;
}

} // namespace

template <typename Args> bool Calls::call(int file, uint32_t request, Args &args) const {
    return platform_.driver_call(file, request, &args) >= 0;
}

// ---- About the GPU ----

Calls::Igpu Calls::describe_gpu() const {
    Igpu igpu;
    igpu.info.address = kGpuAddress;

    const int control = platform_.open_device(kControlPath);
    if (control < 0) return igpu;
    GpuDescription           gpu{};
    DescribeGpuArgs          describe{sizeof gpu, address_of(&gpu)};
    std::array<uint32_t, 32> tpcs{};
    ListTpcsArgs             list{sizeof tpcs, 0, address_of(&tpcs)};
    const bool known = call(control, kDescribeGpu, describe) && call(control, kListTpcs, list);
    platform_.close_device(control);
    if (!known) return igpu;

    for (const uint32_t tpcs_of_gpc : tpcs) {
        if (tpcs_of_gpc) igpu.info.topology.gpcs++;
        igpu.info.topology.tpcs += static_cast<unsigned>(std::popcount(tpcs_of_gpc));
    }
    igpu.info.chip    = find_chip(gpu.architecture, gpu.implementation);
    igpu.compute_type = gpu.compute_type;
    return igpu;
}

// ---- Subcontexts ----

std::optional<uint32_t> Calls::create_subcontext(int group, int address_space) const {
    CreateSubcontextArgs args{kAsyncSubcontext, address_space, kGraphicsSubcontext, 0};
    if (!accepted(call(group, kCreateSubcontext, args), "create a subcontext")) return std::nullopt;

    // When it has no others left, the driver gives out the one for graphics, but only if nobody has it. As soon
    // as Vulkan has a channel in there, it returns an error instead. So this one is ours to delete.
    if (args.subcontext != kGraphicsSubcontext) return args.subcontext;
    log_error("NVIDIA's driver has no more subcontexts for compute work");
    delete_subcontext(group, args.subcontext);
    return std::nullopt;
}

void Calls::delete_subcontext(int group, uint32_t subcontext) const {
    DeleteSubcontextArgs args{subcontext, 0};
    call(group, kDeleteSubcontext, args);
}

// ---- Channels ----

std::optional<int> Calls::create_channel(int run_list, int address_space) const {
    const int control = platform_.open_device(kControlPath);
    if (control < 0) {
        log_error("cannot open the device file \"%s\"", kControlPath);
        return std::nullopt;
    }
    CreateChannelArgs args{.run_list = run_list};
    const bool        created = accepted(call(control, kCreateChannel, args), "create a channel");
    platform_.close_device(control);
    if (!created) return std::nullopt;

    const int           channel = args.file;
    SetAddressSpaceArgs use{channel};
    if (accepted(call(address_space, kSetAddressSpace, use), "select a channel's address space"))
        return channel;
    close_channel(channel);
    return std::nullopt;
}

void Calls::close_channel(int channel) const { platform_.close_device(channel); }

bool Calls::add_channel(int group, int channel, uint32_t subcontext) const {
    AddChannelArgs args{channel, subcontext, {}};
    return accepted(call(group, kAddChannel, args), "put a channel into Vulkan's group");
}

void Calls::remove_channel(int group, int channel) const {
    // The driver adds commands of its own at the end. While these are running, it refuses this call
    // with EAGAIN, and expects us to try again.
    for (int attempt = 0; attempt < 10; attempt++) {
        RemoveChannelArgs args = channel;
        if (call(group, kRemoveChannel, args) || errno != EAGAIN) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

bool Calls::start_channel(int channel, uint32_t ring_entries, uint32_t compute_type) const {
    // A new mode has to wait until CUDA's kernels have finished. The watchdog must not mistake that
    // for a channel that hangs.
    SetWatchdogArgs  watchdog{kWatchdogOff, 0};
    StartChannelArgs ring{ring_entries, {}};
    CreateObjectArgs object{compute_type, 0, 0};
    return accepted(call(channel, kSetWatchdog, watchdog), "switch off a channel's watchdog") &&
           accepted(call(channel, kStartChannel, ring), "start a channel") &&
           accepted(call(channel, kCreateObject, object), "create a compute object");
}

// ---- Memory for the CPU and the GPU ----

std::optional<Calls::Page> Calls::allocate_page(int address_space) const {
    const std::optional<int> file = allocate_file();
    if (!file) return std::nullopt;

    Page page;
    page.on_cpu = platform_.map(*file, kPageSize);
    if (!page.on_cpu) log_error("cannot map memory of NVIDIA's driver");

    MapOnGpuArgs args{};
    args.compressed_kind = kNotCompressed;
    args.kind            = kPlain;
    args.memory          = *file;
    args.page_size       = kPageSize;
    const bool mapped =
        page.on_cpu && accepted(call(address_space, kMapOnGpu, args), "map memory on the GPU");
    page.on_gpu = args.address;

    platform_.close_device(*file); // The memory stays as long as it is mapped.
    if (mapped) return page;
    if (page.on_cpu) platform_.unmap(page.on_cpu, kPageSize);
    return std::nullopt;
}

// Allocates a page of memory, and returns it as a file.
std::optional<int> Calls::allocate_file() const {
    const int nvmap = platform_.open_device(kMemoryPath);
    if (nvmap < 0) {
        log_error("cannot open the device file \"%s\"", kMemoryPath);
        return std::nullopt;
    }
    std::optional<int> file;
    MemoryArgs         memory{};
    memory.size = kPageSize;
    if (accepted(call(nvmap, kCreateMemory, memory), "create memory")) {
        AllocateMemoryArgs pages{memory.number, kOrdinaryMemory, kWriteCombined | kTagOfVulkan, kPageSize,
                                 kAnyNode};
        MemoryArgs         exported{};
        exported.number = memory.number;
        const auto allocated = [&] {
            return call(nvmap, kAllocateMemoryOnNode, pages) ||
                   (errno == ENOTTY && call(nvmap, kAllocateMemory, pages)); // It is an older version.
        };
        if (accepted(allocated(), "allocate memory") &&
            accepted(call(nvmap, kExportMemory, exported), "make a file from memory"))
            file = exported.file;
        platform_.driver_call(nvmap, kFreeMemory, reinterpret_cast<void *>(uintptr_t{memory.number}));
    }
    platform_.close_device(nvmap);
    return file;
}

void Calls::free_page(int address_space, const Page &page) const {
    UnmapOnGpuArgs args{page.on_gpu};
    call(address_space, kUnmapOnGpu, args);
    platform_.unmap(page.on_cpu, kPageSize);
}

// ---- Vulkan's memory for CUDA ----

bool Calls::map_there_too(int address_space, MapOnGpuArgs mapping, uint64_t size) const {
    ReserveAddressesArgs addresses{size / kPageSize, kPageSize, kAtThisAddress, mapping.address, {}};
    if (!accepted(call(address_space, kReserveAddresses, addresses), "reserve addresses for CUDA"))
        return false;
    const uint64_t address = mapping.address;
    mapping.flags |= kAtThisAddress;
    mapping.size = size;
    if (accepted(call(address_space, kMapOnGpu, mapping), "map Vulkan's memory for CUDA")) return true;
    unmap_there(address_space, address, size);
    return false;
}

void Calls::unmap_there(int address_space, uint64_t address, uint64_t size) const {
    ReleaseAddressesArgs args{address, size / kPageSize, kPageSize, {}};
    call(address_space, kReleaseAddresses, args);
}

// ---- Commands ----

Submitted Calls::submit(int channel, uint64_t address, size_t words) const {
    // NVIDIA's public headers define this format in open-gpu-doc, classes/host/clc76f.h (GP_ENTRY).
    const uint64_t entry = address | uint64_t{words} << 42;
    SubmitArgs     args{address_of(&entry), 1, kDoNotKeepMemory, {}};
    if (call(channel, kSubmit, args)) return Submitted::Yes;
    return errno == EAGAIN ? Submitted::NoRoom : Submitted::Refused;
}

} // namespace culkan::nvgpu

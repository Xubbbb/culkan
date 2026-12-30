#include "drivers/rm/calls.h"

#include "core/log.h"
#include "platform/platform.h"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <memory>
#include <sys/ioctl.h>

namespace culkan::rm {
namespace {

// What a call returns if ioctl() itself fails. It is NVIDIA's code for an error of any kind.
constexpr uint32_t kGenericError = 0xffff;

// Writes a refusal to the log.
bool accepted(uint32_t status, const char *what) {
    if (status == 0) return true;
    log_error("NVIDIA's driver refused to %s (status 0x%x)", what, status);
    return false;
}

} // namespace

// ---- The calls themselves ----

template <typename Args> bool Calls::call(int file, Args &args) const {
    return platform_.driver_call(file, _IOWR('F', Args::kNumber, Args), &args) == 0;
}

template <typename Args> uint32_t Calls::call_rm(int file, Args &args) const {
    return call(file, args) ? args.status : kGenericError;
}

template <typename Args> uint32_t Calls::call_uvm(int file, WithRoom<Args> &args) const {
    if (platform_.driver_call(file, Args::kRequest, &args) != 0) return kGenericError;
    // The status is the last field. If this version has more fields than we know, an error is further behind.
    const bool is_elsewhere = std::ranges::any_of(args.unknown, [](char byte) { return byte != 0; });
    return is_elsewhere ? kGenericError : args.known.status;
}

template <typename Parameters>
uint32_t Calls::control(ClientId client, Handle object, uint32_t command,
                        Parameters &parameters) const {
    ControlArgs args{};
    args.client          = client.handle;
    args.object          = object;
    args.command         = command;
    args.parameters      = &parameters;
    args.parameters_size = sizeof parameters;
    return call_rm(client.file, args);
}

// ---- About the driver ----

std::optional<Version> Calls::ask_version() const {
    const int file = platform_.open_device(kRmPath);
    if (file < 0) return std::nullopt;
    AskVersionArgs args{};
    args.question       = kWhichVersion;
    const bool answered = call(file, args);
    platform_.close_device(file);
    if (!answered) return std::nullopt;

    // Some versions only have two parts, such as 535.98.
    Version version{};
    args.version[sizeof args.version - 1] = '\0';
    if (std::sscanf(args.version, "%u.%u.%u", &version[0], &version[1], &version[2]) < 2)
        return std::nullopt;
    return version;
}

// ---- About a GPU ----

Calls::GpuDescription Calls::describe_gpu(ClientId client, Handle subdevice, uint32_t number) const {
    GpuDescription gpu;
    describe_chip(gpu.info, client, subdevice);
    find_card(gpu, client, number);
    return gpu;
}

// Which chip is it, and which of its parts work?
void Calls::describe_chip(GpuInfo &info, ClientId client, Handle subdevice) const {
    ChipParameters chip{};
    GpcsParameters gpcs{};
    if (control(client, subdevice, kGetChip, chip) || control(client, subdevice, kGetGpcs, gpcs))
        return;
    for (uint32_t gpc = 0; gpc < 32; gpc++) {
        if (!(gpcs.gpcs >> gpc & 1)) continue;
        TpcsParameters tpcs{};
        tpcs.gpc = gpc;
        if (control(client, subdevice, kGetTpcs, tpcs)) return;
        info.topology.gpcs += 1;
        info.topology.tpcs += static_cast<unsigned>(std::popcount(tpcs.tpcs));
    }
    // This comes last. If anything is missing, the chip counts as unknown, because a quota could be
    // too high for it.
    info.chip = find_chip(chip.architecture, chip.implementation);
}

// Where is it on the PCI bus and in the file system? The driver and the file system number the GPUs
// differently, but both know their ids.
void Calls::find_card(GpuDescription &gpu, ClientId client, uint32_t number) const {
    ListCardsArgs list{};
    call(client.file, list);
    for (const ListCardsArgs::Card &card : list.cards) {
        if (!card.valid) continue;
        GpuNumberParameters id{};
        id.id = card.id;
        if (control(client, client.handle, kGetGpuNumber, id) || id.gpu != number) continue;
        char address[sizeof "0000:00:00.0"];
        std::snprintf(address, sizeof address, "%04x:%02x:%02x.0", card.pci_domain & 0xffff,
                      card.pci_bus, card.pci_slot);
        gpu.info.address = address;
        gpu.file         = "/dev/nvidia" + std::to_string(card.minor);
        return;
    }
}

// ---- Objects ----

Handle Calls::create_with(ClientId client, Handle parent, uint32_t type, void *parameters,
                          const char *what) const {
    CreateArgs args{};
    args.client     = client.handle;
    args.parent     = parent;
    args.type       = type;
    args.parameters = parameters;
    return accepted(call_rm(client.file, args), what) ? args.object : 0;
}

Handle Calls::duplicate(ClientId client, Handle parent, Handle from_client, Handle object,
                        const char *what) const {
    DuplicateArgs args{};
    args.client      = client.handle;
    args.parent      = parent;
    args.from_client = from_client;
    args.from_object = object;
    return accepted(call_rm(client.file, args), what) ? args.object : 0;
}

void Calls::free(ClientId client, Handle object) const {
    FreeArgs args{};
    args.client = client.handle;
    args.object = object;
    call_rm(client.file, args);
}

// ---- Channels ----

Handle Calls::create_channel(ClientId client, Handle group, uint32_t type,
                             const ChannelParametersStart &start, Handle control_memory,
                             uint64_t control_offset) const {
    const auto create_from = [&](auto parameters) {
        parameters.start             = start;
        parameters.control_memory[0] = control_memory;
        parameters.control_offset[0] = control_offset;
        parameters.engine            = kGraphicsEngine;
        return create(client, group, type, parameters, "create a channel");
    };
    return version_ < Version{610} ? create_from(ChannelParametersBefore610{})
                                   : create_from(ChannelParameters{});
}

std::optional<uint32_t> Calls::start_channel(ClientId client, Handle channel) const {
    const auto start_with = [&](auto parameters) {
        parameters.enable = 1;
        return control(client, channel, kScheduleChannel, parameters);
    };
    uint32_t engine   = kGraphicsEngine;
    uint32_t doorbell = 0;
    if (!accepted(control(client, channel, kSelectEngine, engine), "select a channel's engine") ||
        !accepted(version_ < Version{575} ? start_with(ScheduleParametersBefore575{})
                                          : start_with(ScheduleParameters{}),
                  "start a channel") ||
        !accepted(control(client, channel, kGetDoorbellNumber, doorbell),
                  "tell a channel's doorbell number"))
        return std::nullopt;
    return doorbell;
}

uint32_t Calls::start_channel_of_cuda(ClientId client, Handle channel,
                                      const ControlArgs &group) const {
    ControlArgs args = group;
    args.object      = channel;
    args.command     = kScheduleChannel;
    const uint32_t status = call_rm(client.file, args);
    accepted(status, "start one of CUDA's channels in the graphics context");
    return status;
}

// ---- Memory ----

uint64_t Calls::map_on_gpu(ClientId client, Handle device, Handle range, Handle memory,
                           uint64_t size) const {
    const auto map_with = [&](auto args) -> uint64_t {
        args.client = client.handle;
        args.device = device;
        args.range  = range;
        args.memory = memory;
        args.size   = size;
        args.flags  = kMapCpuCached;
        return accepted(call_rm(client.file, args), "map memory for the GPU") ? args.address : 0;
    };
    return version_ < Version{580} ? map_with(MapOnGpuArgsBefore580{}) : map_with(MapOnGpuArgs{});
}

void *Calls::map_for_cpu(ClientId client, Handle parent, Handle object, size_t size, uint32_t flags,
                         const std::string &path) const {
    const int file = platform_.open_device(path.c_str());
    if (file < 0) {
        log_error("cannot open the device file \"%s\"", path.c_str());
        return nullptr;
    }
    if (path != kRmPath) {
        RegisterFileArgs args{client.file};
        call(file, args);
    }

    MapForCpuArgs args{};
    args.client = client.handle;
    args.parent = parent;
    args.object = object;
    args.size   = size;
    args.flags  = flags;
    args.file   = file;
    void *address = nullptr;
    if (accepted(call_rm(client.file, args), "map an object for the CPU")) {
        address = platform_.map(file, size);
        if (!address) log_error("cannot map the device file \"%s\"", path.c_str());
    }
    platform_.close_device(file); // The mapping stays.
    return address;
}

void Calls::unmap(void *address, size_t size) const { platform_.unmap(address, size); }

bool Calls::reserve_for_cuda(int uvm_file, uint64_t address, uint64_t size) const {
    WithRoom<ReserveRangeArgs> args{{address, size, 0}};
    return accepted(call_uvm(uvm_file, args), "reserve an address of Vulkan's for CUDA");
}

bool Calls::map_for_cuda(const UvmSpace &space, Handle memory, uint64_t address,
                         uint64_t size) const {
    const auto map_with = [&]<typename Args>(std::unique_ptr<WithRoom<Args>> all) {
        Args &args       = all->known;
        args.address     = address;
        args.size        = size;
        args.gpus[0].gpu = space.gpu;
        args.gpu_count   = 1;
        args.client_file = space.client.file;
        args.client      = space.client.handle;
        args.memory      = memory;
        return accepted(call_uvm(space.file, *all), "map memory of Vulkan's for CUDA");
    };
    // This is too large for the stack of somebody else's thread.
    return version_ < kMapIntoRangeChanged
               ? map_with(std::make_unique<WithRoom<MapIntoRangeArgsBefore550>>())
               : map_with(std::make_unique<WithRoom<MapIntoRangeArgs>>());
}

void Calls::unmap_for_cuda(int uvm_file, uint64_t address, uint64_t size) const {
    if (version_ < Version{590}) {
        WithRoom<FreeRangeArgsBefore590> args{{address, size, 0}};
        call_uvm(uvm_file, args);
    } else {
        WithRoom<FreeRangeArgs> args{{address, 0}};
        call_uvm(uvm_file, args);
    }
}

} // namespace culkan::rm

#include "fake_kernel.h"

#include "test.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <sys/ioctl.h>

namespace test {

using namespace culkan;
using namespace culkan::rm;

namespace {

thread_local const void *t_announced = nullptr;

// Some of the driver's status codes.
constexpr uint32_t kDone            = 0;
constexpr uint32_t kInUse           = 0x19;
constexpr uint32_t kRefused         = 0x1a;
constexpr uint32_t kInvalidArgument = 0x1f;
constexpr uint32_t kInvalidClient   = 0x23;
constexpr uint32_t kInvalidSize     = 0x25;
constexpr uint32_t kNotFound        = 0x57;

// The backend has done something that it must never do.
void complain(const char *what) {
    std::printf("the kernel or the GPU would not forgive this: %s\n", what);
    fail();
}

std::string hex(unsigned long value) {
    char text[20];
    std::snprintf(text, sizeof text, "%lx", value);
    return text;
}

// A call to RM, also if it is wrapped in another one.
struct RmCall {
    RmCall(unsigned long request, const void *given)
        : number(_IOC_NR(request)), size(_IOC_SIZE(request)), arguments(const_cast<void *>(given)) {
        if (number != WrappedArgs::kNumber || size != sizeof(WrappedArgs) || !given) return;
        const auto wrapped = *static_cast<const WrappedArgs *>(given);
        number             = wrapped.number;
        size               = wrapped.size;
        arguments          = wrapped.arguments;
    }

    // The driver only accepts arguments that are exactly as large as it expects.
    template <typename Args> Args *as() const {
        const bool is_it = number == Args::kNumber && size == sizeof(Args) && arguments;
        return is_it ? static_cast<Args *>(arguments) : nullptr;
    }

    unsigned number;
    size_t   size;
    void    *arguments;
};

// How large the parameters of a new object are at least. 0 if it can do without.
size_t size_of_parameters(uint32_t type) {
    if (type == kDevice) return sizeof(DeviceParameters);
    if (type == kChannelGroup) return sizeof(ChannelGroupParameters);
    if (type == kSubcontext) return sizeof(SubcontextParameters);
    if (is_channel(type)) return sizeof(ChannelParameters);
    return 0;
}

// A newer driver may copy more parameters than Culkan knows. It must find zeros there.
void check_room(const CreateArgs &args) {
    const size_t size = size_of_parameters(args.type);
    if (!size) return;
    const auto *more = static_cast<const char *>(args.parameters) + size;
    if (std::any_of(more, more + 256, [](char byte) { return byte != 0; }))
        complain("a newer driver would find something else behind the parameters");
}

bool is_turing(const FakeGpu &gpu) { return gpu.architecture == 0x160; }

// Does the GPU know the commands with which Vulkan's driver sets up a switch buffer?
bool has_switch_buffer(const FakeGpu &gpu) {
    return gpu.architecture == 0x190 || (gpu.architecture == 0x170 && gpu.implementation != 0);
}

// What a call is about: the type of a new object, or the number of a command.
uint32_t subject_of(const CreateArgs &args) { return args.type; }
uint32_t subject_of(const ControlArgs &args) { return args.command; }
template <typename Args> uint32_t subject_of(const Args &) { return 0; }

} // namespace

FakeGpu second_gpu() {
    FakeGpu gpu;
    gpu.bus   = 2;
    gpu.minor = 1;
    gpu.uuid  = {2};
    return gpu;
}

uint32_t compute_type_of(const FakeGpu &gpu) {
    if (is_turing(gpu)) return 0xc5c0;
    if (gpu.architecture == 0x170) return gpu.implementation == 0 ? 0xc6c0 : 0xc7c0;
    return 0xc9c0;
}

FakeKernel::~FakeKernel() {
    gpu_ends_ = true;
    if (gpu_.joinable()) gpu_.join();
}

// ---- Calls that arrive ----

const void *FakeKernel::announce(const void *arguments) {
    return std::exchange(t_announced, arguments);
}

int FakeKernel::driver_call(int file, unsigned long request, void *arguments) {
    const bool ours = arguments != t_announced;
    if (before_own_call && ours && _IOC_TYPE(request) == 'F') {
        const auto function = before_own_call; // It may replace itself.
        function(_IOC_NR(request));
    }
    const int result = do_call(file, request, arguments);
    const int error  = errno;
    if (after_program_call && !ours) after_program_call();
    errno = error;
    return result;
}

int FakeKernel::do_call(int file, unsigned long request, void *arguments) {
    std::unique_lock lock(mutex_);
    if (RecordedPlatform::path_of(file) == kOtherDevice) return 0;
    if (_IOC_TYPE(request) == 'F')
        if (const auto *args = RmCall(request, arguments).as<ControlArgs>())
            if (changes_context(args->command)) check_quiet(lock, *args);

    was_recorded_    = true; // own_call() is called if it is not.
    const int result = RecordedPlatform::driver_call(file, request, arguments);
    if (!was_recorded_ || result != 0 || !arguments) return result;

    const int error = errno;
    if (_IOC_TYPE(request) == 'F') {
        const auto *args = RmCall(request, arguments).as<CreateArgs>();
        if (args && args->status == kDone && !is_client(args->type) &&
            check_creation(file, *args) != kDone)
            complain("the driver would refuse an object that a recorded program creates");
    }
    learn(file, request, arguments, false);
    errno = error;
    return result;
}

int FakeKernel::own_call(int file, unsigned long request, void *arguments) {
    was_recorded_   = false;
    const bool ours = arguments != t_announced;
    if (ours) errno = EIO; // Culkan must not rely on this, and must not leave it to the program.
    return answer(file, request, arguments, ours);
}

int FakeKernel::answer(int file, unsigned long request, void *arguments, bool ours) {
    if (_IOC_TYPE(request) != 'F') return answer_uvm(file, request, arguments, ours);

    // Lets a function decide about a call, and learns from the call if that agrees.
    const RmCall call(request, arguments);
    const auto   decide = [&](auto &args, const std::string &name, auto function) {
        const uint32_t subject = subject_of(args);
        if (ours) own_calls.push_back(subject ? name + " " + hex(subject) : name);
        const Refusal &refusal = ours ? refuse : refuse_program;
        const bool     refused = refusal && refusal(call.number, subject);
        if (refused && refusals_are_errors) {
            errno = EINVAL;
            return -1;
        }
        const uint32_t status = refused ? kRefused : function();
        if constexpr (requires { args.status; }) {
            args.status = status;
        } else if (status != kDone) {
            errno = EINVAL;
            return -1;
        }
        if (status == kDone) learn(file, request, arguments, ours);
        return 0;
    };

    if (auto *args = call.as<CreateArgs>()) {
        if (ours) check_room(*args);
        return decide(*args, "create", [&] { return create(file, *args); });
    }
    if (auto *args = call.as<DuplicateArgs>())
        return decide(*args, "duplicate", [&] { return duplicate_object(file, *args); });
    if (auto *args = call.as<FreeArgs>())
        return decide(*args, "free", [&] { return free(file, *args); });
    if (auto *args = call.as<ControlArgs>())
        return decide(*args, "command", [&] { return control(file, *args); });
    if (auto *args = call.as<AllocateMemoryArgs>())
        return decide(*args, "allocate", [&] { return allocate(file, *args); });
    if (auto *args = call.as<MapForCpuArgs>())
        return decide(*args, "map for the CPU", [&] { return map_for_cpu(file, *args); });
    if (auto *args = call.as<MapOnGpuArgs>(); args && version >= Version{580})
        return decide(*args, "map on the GPU", [&] { return map_on_gpu(file, *args); });
    if (auto *args = call.as<MapOnGpuArgsBefore580>(); args && version < Version{580})
        return decide(*args, "map on the GPU", [&] { return map_on_gpu(file, *args); });
    if (auto *args = call.as<ListCardsArgs>())
        return decide(*args, "list cards", [&] { return list_cards(*args); });
    if (auto *args = call.as<RegisterFileArgs>())
        return decide(*args, "register a file", [&] {
            registered_[file] = args->client_file;
            return kDone;
        });
    if (auto *args = call.as<AskVersionArgs>())
        return decide(*args, "ask for the version", [&] {
            const auto [a, b, c] = version;
            std::snprintf(args->version, sizeof args->version, "%u.%02u.%02u", a, b, c);
            if (told_version)
                std::snprintf(args->version, sizeof args->version, "%s", told_version->c_str());
            return args->question == kWhichVersion ? kDone : kInvalidArgument;
        });
    errno = EINVAL;
    return -1;
}

int FakeKernel::answer_uvm(int file, unsigned long request, void *arguments, bool ours) {
    if (RecordedPlatform::path_of(file) != kUvmPath || !arguments) {
        errno = EINVAL;
        return -1;
    }
    const auto decide = [&](auto &args, const std::string &name, auto function) {
        if (ours) own_calls.push_back(name);
        const Refusal &refusal = ours ? refuse : refuse_program;
        const bool     refused = refusal && refusal(request, 0);
        if (refused && refusals_are_errors) {
            errno = EINVAL;
            return -1;
        }
        args.status = refused ? kRefused : function();
        if (args.status == kDone) learn_uvm(file, request, arguments);
        if (ours && uvm_has_new_fields) {
            uint32_t *new_fields = reinterpret_cast<uint32_t *>(&args + 1);
            if (std::any_of(new_fields, new_fields + 8, [](uint32_t value) { return value != 0; }))
                complain("nvidia-uvm finds something in a field that Culkan does not know");
            new_fields[7] = std::exchange(args.status, 0);
        }
        return 0;
    };

    UvmFile &uvm = uvm_files_[file];
    switch (request) {
    case RegisterAddressSpaceArgs::kRequest: {
        auto &args = *static_cast<RegisterAddressSpaceArgs *>(arguments);
        return decide(args, "register an address space", [&] {
            if (!accepts(args.client_file, args.client)) return kInvalidClient;
            return uvm.address_spaces.contains(args.gpu) ? kInUse : kDone;
        });
    }
    case UnregisterAddressSpaceArgs::kRequest: {
        auto &args = *static_cast<UnregisterAddressSpaceArgs *>(arguments);
        return decide(args, "unregister an address space",
                      [&] { return uvm.address_spaces.contains(args.gpu) ? kDone : kNotFound; });
    }
    case ReserveRangeArgs::kRequest: {
        auto &args = *static_cast<ReserveRangeArgs *>(arguments);
        return decide(args, "reserve for CUDA", [&] { return reserve_range(file, args, ours); });
    }
    case MapIntoRangeArgs::kRequest: {
        if (version < kMapIntoRangeChanged) {
            auto &args = *static_cast<MapIntoRangeArgsBefore550 *>(arguments);
            return decide(args, "map for CUDA", [&] { return map_into_range(file, args); });
        }
        auto &args = *static_cast<MapIntoRangeArgs *>(arguments);
        return decide(args, "map for CUDA", [&] { return map_into_range(file, args); });
    }
    case FreeRangeArgs::kRequest: {
        const auto free_range = [&](uint64_t address, uint64_t size) {
            const auto range = uvm.ranges.find(address);
            if (range == uvm.ranges.end() || range->second.size != size) return kNotFound;
            uvm.ranges.erase(range);
            check_shared_contexts();
            return kDone;
        };
        if (version < Version{590}) {
            auto &args = *static_cast<FreeRangeArgsBefore590 *>(arguments);
            return decide(args, "unmap for CUDA",
                          [&] { return free_range(args.address, args.size); });
        }
        auto &args = *static_cast<FreeRangeArgs *>(arguments);
        return decide(args, "unmap for CUDA", [&] {
            const auto range = uvm.ranges.find(args.address);
            return free_range(args.address, range == uvm.ranges.end() ? 0 : range->second.size);
        });
    }
    default:
        errno = EINVAL;
        return -1;
    }
}

// ---- What the driver decides ----

// The driver only accepts a client through the file that it was created with.
bool FakeKernel::accepts(int file, Handle client) {
    const Object *found = find(client, client);
    return found && found->file == file;
}

uint32_t FakeKernel::create(int file, CreateArgs &args) {
    if (is_client(args.type)) {
        if (RecordedPlatform::path_of(file) != kRmPath) return kInvalidArgument;
        args.object = next_client_++;
        args.type   = 0x41;
        return kDone;
    }
    const uint32_t status = check_creation(file, args);
    if (status == kDone && !args.object) args.object = next_object_++;
    return status;
}

uint32_t FakeKernel::check_creation(int file, const CreateArgs &args) {
    constexpr uint32_t kEvent = 0x79; // NV01_EVENT_OS_EVENT
    if (args.type != kEvent && !accepts(file, args.client)) return kInvalidClient;
    const size_t needed = size_of_parameters(args.type);
    if (needed && !args.parameters) return kInvalidArgument;
    if (args.parameters_size && args.parameters_size < needed) return kInvalidSize;
    const Object *parent = find(args.client, args.parent);
    if (!parent) return kNotFound;
    if (args.object && find(args.client, args.object)) return kInUse;

    if (args.type == kSubcontext) {
        if (parent->type != kChannelGroup) return kInvalidArgument;
        // A channel without a subcontext turns them off for the whole group.
        for (const auto &[key, object] : objects_)
            if (is_channel(object.type) && object.context == parent->context && !object.subcontext)
                return kInvalidArgument;
    }
    if (is_channel(args.type)) {
        const auto &start = *static_cast<const ChannelParametersStart *>(args.parameters);
        if (!start.subcontext) return kDone;
        const Object *subcontext = find(args.client, start.subcontext);
        if (!subcontext || subcontext->context != parent->context) return kNotFound;
    }
    if (is_compute(args.type)) {
        if (args.type != compute_type_of(gpu_of(args.client, *parent))) return kInvalidArgument;
        // In a context for graphics, only some channels can run compute work.
        const bool async = (parent->flags & kAsyncCompute) == kAsyncCompute;
        if (!parent->is_vulkans && is_shared(*parent) && !async) return kInvalidArgument;
        if (parent->ours && !async) return kInvalidArgument;
    }
    return kDone;
}

uint32_t FakeKernel::duplicate_object(int file, DuplicateArgs &args) {
    if (!accepts(file, args.client)) return kInvalidClient;
    if (!find(args.client, args.parent)) return kNotFound;
    if (!find(args.from_client, args.from_object)) return kNotFound;
    args.object = next_object_++;
    return kDone;
}

uint32_t FakeKernel::free(int file, const FreeArgs &args) {
    if (!accepts(file, args.client)) return kInvalidClient;
    return find(args.client, args.object) ? kDone : kNotFound;
}

uint32_t FakeKernel::control(int file, ControlArgs &args) {
    if (!accepts(file, args.client)) return kInvalidClient;
    Object *object = find(args.client, args.object);
    if (!object) return kNotFound;

    const auto has_size = [&](size_t size) {
        return args.parameters && args.parameters_size == size;
    };
    const size_t schedule_size = version < Version{575} ? sizeof(ScheduleParametersBefore575)
                                                        : sizeof(ScheduleParameters);
    switch (args.command) {
    case kGetChip: {
        if (!has_size(sizeof(ChipParameters))) return kInvalidSize;
        const FakeGpu &gpu        = gpu_of(args.client, *object);
        auto          &parameters = *static_cast<ChipParameters *>(args.parameters);
        parameters.architecture   = gpu.architecture;
        parameters.implementation = gpu.implementation;
        return kDone;
    }
    case kGetGpcs: {
        if (!has_size(sizeof(GpcsParameters))) return kInvalidSize;
        const size_t gpcs = gpu_of(args.client, *object).tpcs.size();
        static_cast<GpcsParameters *>(args.parameters)->gpcs = (1u << gpcs) - 1;
        return kDone;
    }
    case kGetTpcs: {
        if (!has_size(sizeof(TpcsParameters))) return kInvalidSize;
        auto &parameters = *static_cast<TpcsParameters *>(args.parameters);
        parameters.tpcs  = (1u << gpu_of(args.client, *object).tpcs.at(parameters.gpc)) - 1;
        return kDone;
    }
    case kGetGpuNumber: {
        if (!has_size(sizeof(GpuNumberParameters))) return kInvalidSize;
        auto &parameters = *static_cast<GpuNumberParameters *>(args.parameters);
        parameters.gpu   = parameters.id >> 8;
        return parameters.gpu < gpus.size() ? kDone : kInvalidArgument;
    }
    case kScheduleGroup:
    case kScheduleChannel:
        return has_size(schedule_size) ? kDone : kInvalidSize;
    case kSelectEngine:
        return has_size(sizeof(uint32_t)) ? kDone : kInvalidSize;
    case kGetDoorbellNumber:
        if (!has_size(sizeof(uint32_t))) return kInvalidSize;
        object->doorbell_number = next_doorbell_++;
        std::memcpy(args.parameters, &object->doorbell_number, sizeof(uint32_t));
        return kDone;
    case kSetInterruption: {
        if (!has_size(sizeof(InterruptionParameters))) return kInvalidSize;
        const Handle named = static_cast<InterruptionParameters *>(args.parameters)->channel;
        const bool   has_channel = std::any_of(objects_.begin(), objects_.end(), [&](auto &entry) {
            return is_channel(entry.second.type) && is_below(entry.first, named) &&
                   entry.first.first == args.client;
        });
        return has_channel ? kDone : kInvalidArgument;
    }
    case kSetDepthCulling:
        return has_size(sizeof(DepthCullingParameters)) ? kDone : kInvalidSize;
    default:
        return kDone;
    }
}

uint32_t FakeKernel::allocate(int file, AllocateMemoryArgs &args) {
    if (!accepts(file, args.client)) return kInvalidClient;
    if (args.function != kAllocateBySize) return kDone;
    if (args.memory && find(args.client, args.memory)) return kInUse;
    if (!args.memory) args.memory = next_object_++;
    args.size = (args.size + 0xfff) & ~uint64_t{0xfff};
    return kDone;
}

template <typename Args> uint32_t FakeKernel::map_on_gpu(int file, Args &args) {
    if (!accepts(file, args.client)) return kInvalidClient;
    const Object *range = find(args.client, args.range);
    if (!range || !find(args.client, args.memory)) return kNotFound;
    // Each device has an address space of its own. The same things get the same addresses in all. A program can
    // use so much of it that the next free address has more than 40 bits.
    constexpr uint64_t kHigh      = uint64_t{1} << 40;
    const bool         needs_low  = range->highest_address && range->highest_address < kHigh;
    uint64_t &next = next_address_.try_emplace({args.client, args.device}, 0x100000).first->second;
    args.address   = next + (needs_low ? 0 : kHigh);
    next += (args.size + 0xffff) & ~uint64_t{0xffff};
    return kDone;
}

uint32_t FakeKernel::map_for_cpu(int file, const MapForCpuArgs &args) {
    if (!accepts(file, args.client)) return kInvalidClient;
    const Object *object = find(args.client, args.object);
    if (!object) return kNotFound;

    std::string path = kRmPath;
    if (is_doorbell(object->type)) {
        // The registers of a GPU can only be mapped through its own file.
        const FakeGpu &gpu = gpu_of(args.client, *object);
        path               = "/dev/nvidia" + std::to_string(gpu.minor);
        if (!registered_.contains(args.file) || registered_[args.file] != file)
            return kInvalidArgument;
    }
    return RecordedPlatform::path_of(args.file) == path ? kDone : kInvalidArgument;
}

uint32_t FakeKernel::list_cards(ListCardsArgs &args) {
    args = {};
    for (size_t i = 0; i < gpus.size(); i++) {
        // The driver has numbers of its own for the GPUs, in another order.
        ListCardsArgs::Card &card = args.cards[gpus.size() - i];
        card.valid                = 1;
        card.pci_bus              = gpus[i].bus;
        card.id                   = static_cast<uint32_t>(i << 8 | 0x1);
        card.minor                = gpus[i].minor;
    }
    // This GPU has been in another slot before.
    args.cards[0]       = args.cards[1];
    args.cards[0].valid = 0;
    args.cards[0].minor = 9;
    return kDone;
}

uint32_t FakeKernel::reserve_range(int file, const ReserveRangeArgs &args, bool ours) {
    UvmFile &uvm = uvm_files_[file];
    for (const auto &[address, range] : uvm.ranges)
        if (address < args.address + args.size && args.address < address + range.size) return kInUse;
    uvm.ranges[args.address] = {args.size, ours, {}};
    return kDone;
}

template <typename Args> uint32_t FakeKernel::map_into_range(int file, const Args &args) {
    UvmFile   &uvm   = uvm_files_[file];
    const auto range = uvm.ranges.find(args.address);
    if (range == uvm.ranges.end() || range->second.size != args.size) return kInvalidArgument;
    if (args.gpu_count != 1 || !uvm.address_spaces.contains(args.gpus[0].gpu))
        return kInvalidArgument;
    if (!accepts(args.client_file, args.client)) return kInvalidClient;
    const Object *object = find(args.client, args.memory);
    if (!object) return kNotFound;
    range->second.memory[args.gpus[0].gpu] = object->memory;
    return kDone;
}

// ---- What changes because of a call ----

void FakeKernel::learn(int file, unsigned long request, const void *arguments, bool ours) {
    if (_IOC_TYPE(request) != 'F') return learn_uvm(file, request, arguments);
    const RmCall call(request, arguments);

    // In a recording, a call can also have failed.
    if (const auto *created = call.as<CreateArgs>(); created && created->status == kDone)
        learn_creation(file, *created, ours);
    if (const auto *copied = call.as<DuplicateArgs>(); copied && copied->status == kDone)
        learn_duplicate(*copied, ours);
    if (const auto *freed = call.as<FreeArgs>(); freed && freed->status == kDone)
        learn_free(freed->client, freed->object, ours);
    if (const auto *command = call.as<ControlArgs>(); command && command->status == kDone)
        learn_command(*command);
    if (const auto *memory = call.as<AllocateMemoryArgs>(); memory && memory->status == kDone)
        learn_allocation(*memory);
    if (const auto *mapped = call.as<MapOnGpuArgs>(); mapped && mapped->status == kDone)
        learn_mapping(*mapped);
    if (const auto *mapped = call.as<MapOnGpuArgsBefore580>(); mapped && mapped->status == kDone)
        learn_mapping(*mapped);
    if (const auto *shown = call.as<MapForCpuArgs>(); shown && shown->status == kDone && ours)
        attached_[shown->file] = {shown->client, shown->object};
}

void FakeKernel::learn_uvm(int file, unsigned long request, const void *arguments) {
    if (RecordedPlatform::path_of(file) != kUvmPath) return;
    UvmFile &uvm = uvm_files_[file];
    if (request == RegisterAddressSpaceArgs::kRequest) {
        const auto &args             = *static_cast<const RegisterAddressSpaceArgs *>(arguments);
        uvm.address_spaces[args.gpu] = {args.client, args.address_space};
        // This is where a recording tells which id the GPU has.
        const Object *space = find(args.client, args.address_space);
        if (was_recorded_ && space) gpu_of(args.client, *space).uuid = args.gpu;
    }
    if (request == UnregisterAddressSpaceArgs::kRequest) {
        const auto &args = *static_cast<const UnregisterAddressSpaceArgs *>(arguments);
        uvm.address_spaces.erase(args.gpu);
        for (auto &[address, range] : uvm.ranges) {
            const bool was_mapped = range.memory.erase(args.gpu) > 0;
            if (range.ours && was_mapped && range.memory.empty())
                complain("CUDA takes addresses back that Culkan has not given up");
        }
        check_shared_contexts();
    }
}

void FakeKernel::learn_creation(int file, const CreateArgs &args, bool ours) {
    Object object;
    object.type   = args.type;
    object.parent = args.parent;
    object.ours   = ours;
    if (is_client(args.type)) {
        object.file                          = file;
        objects_[{args.object, args.object}] = object;
        return;
    }

    if (args.type == kDevice)
        object.gpu = static_cast<const DeviceParameters *>(args.parameters)->gpu;
    if (args.type == kAddressRange && ours) // A recording does not contain these.
        object.highest_address = static_cast<const AddressRangeParameters *>(args.parameters)->highest_address;
    if (args.type == kSystemMemory && ours) {
        object.memory = std::make_shared<int>();
        object.size   = static_cast<const SystemMemoryParameters *>(args.parameters)->size;
    }

    if (args.type == kChannelGroup) {
        object.context = std::make_shared<FakeContext>();
        // Only in Vulkan's groups, all channels have the same address space.
        const auto &parameters = *static_cast<const ChannelGroupParameters *>(args.parameters);
        object.is_vulkans      = parameters.address_space != 0;
        const bool can_have_one = has_switch_buffer(gpus.at(find(args.client, args.parent)->gpu));
        for (const auto &[key, memory] : objects_) {
            if (key.first != args.client || memory.parent != args.parent ||
                !memory.could_be_switch_buffer || !can_have_one)
                continue;
            if (memory.gpu_address <= object.context->switch_buffer_address) continue;
            object.context->switch_buffer         = memory.memory;
            object.context->switch_buffer_address = memory.gpu_address;
        }
    } else if (const Object *parent = find(args.client, args.parent)) {
        object.context    = parent->context;
        object.is_vulkans = parent->is_vulkans;
    }

    if (is_channel(args.type) && args.parameters) {
        const auto learn_parameters = [&](const auto &parameters) {
            object.flags          = parameters.start.flags;
            object.subcontext     = parameters.start.subcontext;
            object.ring           = parameters.start.ring;
            object.ring_entries   = parameters.start.ring_entries;
            object.control_memory = parameters.control_memory[0];
            object.control_offset = parameters.control_offset[0];
            object.has_engine     = parameters.engine == kGraphicsEngine;
        };
        if (version < Version{610})
            learn_parameters(*static_cast<const ChannelParametersBefore610 *>(args.parameters));
        else learn_parameters(*static_cast<const ChannelParameters *>(args.parameters));
    }
    objects_[{args.client, args.object}] = object;
}

void FakeKernel::learn_duplicate(const DuplicateArgs &args, bool ours) {
    Object object     = *find(args.from_client, args.from_object);
    object.parent     = args.parent;
    object.ours       = ours;
    object.is_vulkans = false;
    objects_[{args.client, args.object}] = object;
}

void FakeKernel::expect_free(Handle client, Handle object) {
    std::lock_guard lock(mutex_);
    for (auto &[key, candidate] : objects_) {
        if (key.first != client || !is_below(key, object)) continue;
        candidate.is_ending = true;
        if (candidate.is_vulkans && candidate.context && is_channel(candidate.type))
            candidate.context->vulkan_leaves = true;
    }
}

void FakeKernel::learn_free(Handle client, Handle object, bool ours) {
    // Vulkan takes a context apart from the first channel that it frees.
    if (!ours)
        for (const auto &[key, freed] : objects_) {
            if (key.first != client || !freed.is_vulkans || freed.ours || !is_channel(freed.type) ||
                !is_below(key, object))
                continue;
            for (const auto &[other_key, other] : objects_)
                if (other.ours && is_channel(other.type) && other.context == freed.context)
                    complain("Vulkan takes a context apart that Culkan has a channel in");
        }

    std::vector<Key> freed;
    for (const auto &[key, candidate] : objects_)
        if (key.first == client && is_below(key, object)) freed.push_back(key);
    check_macro_engine(freed);
    for (const Key &key : freed) objects_.erase(key);

    for (const auto &[key, channel] : objects_)
        if (channel.ours && is_channel(channel.type) && !find(key.first, channel.control_memory))
            complain("the GPU still uses memory that has been freed");
}

// When one side ends, the macro engine must not save its state there later, when the other side uses it.
void FakeKernel::check_macro_engine(const std::vector<Key> &freed) {
    for (const Key &key : freed) {
        const Object &ends = objects_[key];
        if (ends.type != kSubcontext || !ends.context->switch_buffer || !ends.context->saves_macro_engine_state)
            continue;
        const bool cuda_stays = std::ranges::any_of(objects_, [&](const auto &entry) {
            const Object &other = entry.second;
            return other.type == kSubcontext && !other.is_vulkans && !other.is_ending && other.context == ends.context;
        });
        const bool vulkan_stays = is_shared(ends) && !ends.context->vulkan_leaves;
        if (ends.is_vulkans && cuda_stays)
            complain("the macro engine could save its state in memory that Vulkan has freed");
        if (!ends.is_vulkans && vulkan_stays && ends.context->macro_engine_in == key)
            complain("the macro engine will save its state in a subcontext of CUDA that has ended");
    }
}

void FakeKernel::learn_command(const ControlArgs &args) {
    if (args.command == kSetDepthCulling && args.parameters) {
        const auto   &parameters = *static_cast<const DepthCullingParameters *>(args.parameters);
        const Object *channel    = find(args.client, parameters.channel);
        if (!channel || !channel->context) return;
        channel->context->saves_depth_culling = parameters.mode == kSaveDepthCulling;
    }
    if (args.command == kScheduleChannel)
        if (Object *channel = find(args.client, args.object)) {
            channel->started = true;
            // CUDA uses the macro engine to clear a little memory. Programs often do that in a new context.
            if (!channel->is_vulkans && is_shared(*channel))
                channel->context->macro_engine_in = {args.client, channel->subcontext};
        }
    if (args.command == kScheduleGroup)
        for (auto &[key, object] : objects_)
            if (key.first == args.client && object.parent == args.object && is_channel(object.type))
                object.started = true;
    check_shared_contexts();
}

void FakeKernel::learn_allocation(const AllocateMemoryArgs &args) {
    if (args.function != kAllocateBySize) return;
    Object object;
    object.type                   = 0x40; // NV01_MEMORY_LOCAL_USER
    object.parent                 = args.parent;
    object.memory                 = std::make_shared<int>();
    object.size                   = args.size;
    object.could_be_switch_buffer = args.owner == kOwnerIsGraphics && args.size == 0x3000 &&
                                    (args.attributes & kWhereMask) == kContiguousOnGpu &&
                                    !(args.flags & kOnlyReserve);
    objects_[{args.client, args.memory}] = object;
}

template <typename Args> void FakeKernel::learn_mapping(const Args &args) {
    Object *memory = find(args.client, args.memory);
    if (!memory) return;
    memory->gpu_address = args.address;
    if (args.size != memory->size) memory->could_be_switch_buffer = false;
}

// Is this channel, or this subcontext, in a context that has channels of Vulkan?
bool FakeKernel::is_shared(const Object &object) {
    return object.context && std::any_of(objects_.begin(), objects_.end(), [&](const auto &entry) {
        const Object &other = entry.second;
        return other.is_vulkans && !other.ours && is_channel(other.type) &&
               other.context == object.context;
    });
}

// From when CUDA's first channel starts in Vulkan's context, the GPU switches between the two sides.
void FakeKernel::check_shared_contexts() {
    for (const auto &[key, cuda] : objects_) {
        if (!is_channel(cuda.type) || cuda.is_vulkans || !cuda.started || !is_shared(cuda)) continue;
        const FakeContext &context = *cuda.context;
        if (!(cuda.flags & kSecondQueue)) complain("CUDA and graphics are on the same queue");
        if (context.saves_depth_culling)
            complain("the GPU finds no buffer for depth-culling data in CUDA's address space");

        const GpuUuid &gpu = gpu_of(key.first, cuda).uuid;
        const bool     has_buffer =
            std::any_of(uvm_files_.begin(), uvm_files_.end(), [&](const auto &entry) {
                const auto range = entry.second.ranges.find(context.switch_buffer_address);
                if (range == entry.second.ranges.end()) return false;
                const auto memory = range->second.memory.find(gpu);
                return memory != range->second.memory.end() &&
                       memory->second == context.switch_buffer;
            });
        if (context.switch_buffer && !has_buffer)
            complain("the GPU does not find the switch buffer in CUDA's address space");
    }
}

// ---- What exists ----

FakeKernel::Object *FakeKernel::find(Handle client, Handle object) {
    const auto found = objects_.find({client, object});
    return found == objects_.end() ? nullptr : &found->second;
}

// The device that something belongs to.
Handle FakeKernel::device_of(Handle client, const Object &object) {
    Handle device = object.parent;
    while (find(client, device)->type != kDevice) device = find(client, device)->parent;
    return device;
}

FakeGpu &FakeKernel::gpu_of(Handle client, const Object &object) {
    return gpus.at(find(client, device_of(client, object))->gpu);
}

bool FakeKernel::is_below(const Key &key, Handle ancestor) {
    if (ancestor == key.first) return true;
    for (Handle handle = key.second; handle != key.first;) {
        if (handle == ancestor) return true;
        const Object *object = find(key.first, handle);
        if (!object) return false;
        handle = object->parent;
    }
    return false;
}

FakeContext FakeKernel::context(Handle client, Handle group) {
    FakeContext copy;
    change_context(client, group, [&](const FakeContext &context) { copy = context; });
    return copy;
}

void FakeKernel::change_context(Handle client, Handle group,
                                const std::function<void(FakeContext &)> &change) {
    std::lock_guard lock(mutex_);
    const Object   *object = find(client, group);
    if (!object || !object->context) throw std::runtime_error("there is no such context");
    change(*object->context);
}

int FakeKernel::shared_channels() {
    std::lock_guard lock(mutex_);
    return static_cast<int>(std::count_if(objects_.begin(), objects_.end(), [&](const auto &entry) {
        const Object &object = entry.second;
        return is_channel(object.type) && !object.is_vulkans && object.started && is_shared(object);
    }));
}

std::string FakeKernel::leftovers() {
    std::lock_guard lock(mutex_);
    std::string     text;
    for (const auto &[key, object] : objects_)
        if (object.ours) text += "object " + hex(object.type) + ", ";
    for (const auto &[file, uvm] : uvm_files_)
        for (const auto &[address, range] : uvm.ranges)
            if (range.ours) text += "range " + hex(address) + ", ";
    if (!mappings_.empty()) text += std::to_string(mappings_.size()) + " mappings, ";
    if (!own_files_.empty()) text += std::to_string(own_files_.size()) + " open files, ";
    return text;
}

std::string FakeKernel::leftovers_for_cuda() {
    std::lock_guard lock(mutex_);
    std::string     text;
    for (const auto &[key, object] : objects_)
        if (object.ours && !is_vulkans_client(key.first)) text += "object " + hex(object.type) + ", ";
    for (const auto &[file, uvm] : uvm_files_)
        for (const auto &[address, range] : uvm.ranges)
            if (range.ours) text += "range " + hex(address) + ", ";
    return text;
}

bool FakeKernel::is_vulkans_client(Handle client) {
    return std::any_of(objects_.begin(), objects_.end(), [&](const auto &entry) {
        return entry.first.first == client && entry.second.is_vulkans;
    });
}

// ---- Files and mappings ----

int FakeKernel::open_device(const char *path) {
    std::lock_guard lock(mutex_);
    own_calls.push_back(std::string("open ") + path);
    if (refuse && refuse(kOpenDevice, 0)) return -1;
    const int file = RecordedPlatform::open_device(path);
    own_files_.insert(file);
    return file;
}

void FakeKernel::close_device(int file) {
    std::lock_guard lock(mutex_);
    if (own_files_.erase(file) == 0) complain("Culkan closes a file that is not its own");
    registered_.erase(file);
    attached_.erase(file);
    RecordedPlatform::close_device(file);
}

int FakeKernel::open_for_program(const char *path) {
    std::lock_guard lock(mutex_);
    return RecordedPlatform::open_device(path);
}

void FakeKernel::close_for_program(int file) {
    std::lock_guard     lock(mutex_);
    std::vector<Handle> clients;
    for (const auto &[key, object] : objects_)
        if (is_client(object.type) && object.file == file) clients.push_back(key.first);
    for (const Handle client : clients) learn_free(client, client, false);

    // The driver stops the channels of CUDA's address spaces when CUDA closes nvidia-uvm. (This is in
    // uvm_va_space_destroy() in NVIDIA's open kernel modules.)
    for (const auto &[gpu, space] : uvm_files_[file].address_spaces)
        for (auto &[key, object] : objects_)
            if (key.first == space.first && is_channel(object.type) && gpu_of(key.first, object).uuid == gpu)
                object.started = false;
    uvm_files_.erase(file);
    RecordedPlatform::close_device(file);
}

std::string FakeKernel::path_of(int file) {
    std::lock_guard lock(mutex_);
    errno = ENOENT; // The real one can change errno, too.
    return RecordedPlatform::path_of(file);
}

void *FakeKernel::map(int file, size_t size) {
    std::lock_guard lock(mutex_);
    own_calls.push_back("map");
    if (refuse && refuse(kMapDevice, 0)) return nullptr;
    const auto attached = attached_.find(file);
    Object    *object   = attached == attached_.end()
                              ? nullptr
                              : find(attached->second.first, attached->second.second);
    if (!object) {
        complain("Culkan maps a file that nothing is attached to");
        return nullptr;
    }
    void *address       = RecordedPlatform::map(file, size);
    object->cpu_address = static_cast<uint8_t *>(address);
    mappings_[address]  = attached->second;
    if (object->type == kSystemMemory) std::memset(address, 0xee, size); // It has been used before.
    return address;
}

void FakeKernel::unmap(void *address, size_t size) {
    std::lock_guard lock(mutex_);
    const auto      mapping = mappings_.find(address);
    if (mapping == mappings_.end())
        return complain("Culkan unmaps something that it has not mapped");
    const auto [client, handle] = mapping->second;
    for (const auto &[key, channel] : objects_)
        if (key.first == client && channel.control_memory == handle && !gpu_hangs &&
            is_waiting(client, channel))
            complain("Culkan removes a channel in which a command is waiting");
    if (Object *object = find(client, handle)) object->cpu_address = nullptr;
    mappings_.erase(mapping);
    RecordedPlatform::unmap(address, size);
}

void FakeKernel::set_environment(const char *name, const char *value) {
    std::lock_guard lock(mutex_);
    RecordedPlatform::set_environment(name, value);
}

std::string FakeKernel::environment_variable(const std::string &name) {
    std::lock_guard lock(mutex_);
    return environment.contains(name) ? environment.at(name) : "";
}

// ---- The GPU ----

void FakeKernel::start_gpu() {
    gpu_is_needed_++;
    std::call_once(gpu_started_, [this] {
        gpu_ = std::thread([this] {
            while (!gpu_ends_) {
                if (gpu_is_needed_ > 0) run_gpu();
                std::this_thread::sleep_for(std::chrono::microseconds(10));
            }
        });
    });
}

FakeKernel::WorkingGpu::WorkingGpu(FakeKernel &kernel) : kernel_(kernel) { kernel.start_gpu(); }

void FakeKernel::run_gpu() {
    std::lock_guard lock(mutex_);
    if (gpu_hangs) return;
    hear_doorbells();
    for (auto &[key, object] : objects_)
        if ((object.doorbell_rang || object.report) && !object.context->is_busy)
            run_channel(key.first, object);
}

void FakeKernel::hear_doorbells() {
    for (const auto &[key, doorbell] : objects_) {
        if (!is_doorbell(doorbell.type) || !doorbell.cpu_address) continue;
        auto          *bell   = reinterpret_cast<uint32_t *>(doorbell.cpu_address + 0x90);
        const uint32_t number = std::atomic_ref(*bell).exchange(0);
        if (!number) continue;
        for (auto &[channel_key, channel] : objects_)
            if (channel.doorbell_number == number) channel.doorbell_rang = true;
    }
}

void FakeKernel::run_channel(Handle client, Object &channel) {
    channel.doorbell_rang = false;
    if (!channel.started || !channel.has_engine)
        return complain("a doorbell rings for a channel that has not been started");

    // The GPU uses it when it goes from Vulkan's subcontexts to this one.
    const auto is_switch_buffer = [&](const auto &entry) {
        return entry.first.first == client && entry.second.memory == channel.context->switch_buffer;
    };
    if (channel.context->switch_buffer &&
        std::none_of(objects_.begin(), objects_.end(), is_switch_buffer))
        return complain("Vulkan has already freed the switch buffer of a context");

    const Key device{client, device_of(client, channel)};
    while (finish_send(device, channel) && channel.next_entry != end_of_ring(client, channel))
        start_send(device, channel);
}

// Runs the commands of the next send in the ring.
void FakeKernel::start_send(const Key &device, Object &channel) {
    const uint32_t *entry = at_gpu_address(device, channel.ring + channel.next_entry * 8);
    channel.next_entry    = (channel.next_entry + 1) % channel.ring_entries;
    if (!entry) return complain("the GPU does not find the ring");
    const uint64_t  address = entry[0] | uint64_t{entry[1] & 0xff} << 32;
    const uint32_t *words   = at_gpu_address(device, address);
    if (!words) return complain("the GPU does not find the commands");
    channel.report = execute(device.first, channel, words, entry[1] >> 10 & 0x1fffff);
    if (!channel.report) complain("nobody learns that the GPU has finished a send");
}

// Writes down that the GPU has finished the send that it is in, if any. Returns false if it stays there.
bool FakeKernel::finish_send(const Key &device, Object &channel) {
    if (!channel.report) return true;
    if (gpu_stays_in_send) return false;
    if (uint32_t *word = at_gpu_address(device, channel.report->address))
        std::atomic_ref(*word).store(channel.report->number);
    else complain("the GPU does not find the place for a number");
    channel.report.reset();
    return true;
}

// Has the GPU not finished everything that it has got on a channel of Culkan?
bool FakeKernel::is_waiting(Handle client, const Object &channel) {
    return channel.report || end_of_ring(client, channel) != channel.next_entry;
}

// How far Culkan has filled the ring of a channel.
uint32_t FakeKernel::end_of_ring(Handle client, const Object &channel) {
    const Object *control = find(client, channel.control_memory);
    if (!control || !control->cpu_address) return channel.next_entry;
    auto *end = reinterpret_cast<uint32_t *>(control->cpu_address + channel.control_offset + 0x8c);
    return std::atomic_ref(*end).load();
}

uint32_t *FakeKernel::at_gpu_address(const Key &device, uint64_t address) {
    for (const auto &[key, memory] : objects_)
        if (key.first == device.first && memory.parent == device.second && memory.cpu_address &&
            memory.gpu_address <= address && address < memory.gpu_address + memory.size)
            return reinterpret_cast<uint32_t *>(memory.cpu_address + (address - memory.gpu_address));
    return nullptr;
}

std::optional<FakeKernel::Report> FakeKernel::execute(Handle client, Object &channel, const uint32_t *words,
                                                      uint32_t count) {
    FakeContext &context = *channel.context;
    Report       report;
    bool         is_complete = false;

    const auto run = [&](uint32_t method, uint32_t value) {
        switch (method) {
        case 0x0000: context.commands.push_back("object " + hex(value)); break;
        case 0x0148: // The commands from here to 0x14c run as one.
        case 0x014c:
        case 0x0078: // waits until earlier work has finished
        case 0x0068: // the upper half of the number in the report
            break;
        case 0x01e8:
        case 0x0528:
            if (is_turing(gpu_of(client, channel)) != (method == 0x0528))
                complain("the GPU does not select a mode for this command");
            context.mode = value ? CULKAN_INTRA_SM : CULKAN_INTER_SM;
            context.commands.push_back(value ? "intra-SM" : "inter-SM");
            break;
        case 0x0270:
            context.quota = value & 0x1ff;
            context.cap   = value >> 24 & 1 ? CULKAN_CAP_BESIDE_GRAPHICS : CULKAN_CAP_ALWAYS;
            context.commands.push_back("quota " + std::to_string(context.quota) +
                                       (context.cap == CULKAN_CAP_ALWAYS ? " always" : ""));
            break;
        case 0x056c:
            if (!has_switch_buffer(gpu_of(client, channel)))
                complain("the GPU does not know the command for the macro engine");
            context.macro_engine_in = {client, channel.subcontext};
            context.commands.push_back("macro engine");
            break;
        case 0x01ec:
            if (!has_switch_buffer(gpu_of(client, channel)))
                complain("the GPU does not know the command for the macro engine");
            context.saves_macro_engine_state = value != 0;
            context.commands.push_back("macro engine drops its state");
            break;
        case 0x005c: report.address = value; break;
        case 0x0060: report.address |= uint64_t{value} << 32; break;
        case 0x0064: report.number = value; break;
        case 0x006c: is_complete = true; break;
        default: complain("the GPU does not know a command");
        }
    };
    for (uint32_t i = 0; i < count;) {
        const uint32_t header = words[i++];
        const uint32_t method = (header & 0xfff) << 2;
        const uint32_t value  = header >> 16 & 0x1fff;
        if (header >> 29 == 4) run(method, value);
        else if (header >> 29 == 1)
            for (uint32_t k = 0; k < value; k++) run(method + 4 * k, words[i++]);
        else {
            complain("the GPU does not know a kind of command");
            break;
        }
    }
    return is_complete ? std::optional(report) : std::nullopt;
}

// The driver changes a context for Vulkan, which takes a moment. If the command does not say which one, it
// could be any context of the client.
void FakeKernel::check_quiet(std::unique_lock<std::mutex> &lock, const ControlArgs &args) {
    if (gpu_hangs) return;
    const Handle  client = args.client;
    const Object *named  = nullptr;
    if (args.command == kSetDepthCulling && args.parameters_size >= sizeof(DepthCullingParameters))
        named = find(client, static_cast<const DepthCullingParameters *>(args.parameters)->channel);

    std::map<Key, uint32_t> ends;
    for (const auto &[key, channel] : objects_) {
        if (key.first != client || !channel.ours || !is_channel(channel.type)) continue;
        if (named && channel.context != named->context) continue;
        ends[key] = end_of_ring(client, channel);
        if (is_waiting(client, channel))
            complain("a command is waiting while Vulkan's driver changes the context");
    }
    if (ends.empty() || gpu_is_needed_ == 0) return;

    // Only another thread could send something in the meantime.
    lock.unlock();
    std::this_thread::sleep_for(std::chrono::microseconds(50));
    lock.lock();
    for (const auto &[key, end] : ends)
        if (const Object *channel = find(key.first, key.second))
            if (end_of_ring(client, *channel) != end)
                complain("a command arrives while Vulkan's driver changes the context");
}

} // namespace test

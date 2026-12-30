#include "fake_programs.h"

#include "drivers/drivers.h"
#include "test.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <sys/ioctl.h>
#include <utility>

namespace test {

using namespace culkan;
using namespace culkan::rm;

namespace {

constexpr uint32_t kChannel      = 0xc56f; // AMPERE_CHANNEL_GPFIFO_A, which Ada has too
constexpr uint32_t kGraphics     = 0xc997; // ADA_A
constexpr uint32_t kDoorbell     = 0xc361; // VOLTA_USERMODE_A
constexpr uint32_t kAddressSpace = 0x90f1; // FERMI_VASPACE_A

constexpr uint32_t kCopyEngine     = 0xb;
constexpr uint32_t kInSystemMemory = 1u << 25 | 2u << 27;

constexpr Handle kVulkansAddressSpace = 0xbeef0300;

} // namespace

// ---- The process ----

Process::Process(const Config &config) : session(config) { start(); }

// This also tests that the right backend is chosen.
void Process::start() { session.set_driver(culkan::make_driver(session, kernel)); }

culkan_status_t Process::status(unsigned gpu) const {
    culkan_status_t status{};
    CHECK_EQ(session.status(gpu, &status), 0);
    return status;
}

Config with_quota(unsigned quota) {
    Config config;
    config.quota = quota;
    return config;
}

Config without_sharing(Config config) {
    config.share = false;
    return config;
}

// ---- What both libraries do ----

FakeLibrary::FakeLibrary(Process &process, Caller caller) : process_(process), caller_(caller) {
    file_ = process_.kernel.open_for_program(kRmPath);
}

int FakeLibrary::call(int file, unsigned long request, void *arguments) {
    if (before_call) before_call();
    const void *const before = process_.kernel.announce(arguments);
    const int result = process_.session.driver()->on_call({caller_, file, request, arguments});
    if (result != 0) CHECK_EQ(errno, EINVAL);
    process_.kernel.announce(before);
    process_.kernel.run_gpu();
    return result;
}

template <typename Args> int FakeLibrary::call_rm(Args &args) {
    if (!wraps_calls) return call(file_, _IOWR('F', Args::kNumber, Args), &args);
    WrappedArgs wrapped{Args::kNumber, sizeof args, &args};
    return call(file_, _IOWR('F', WrappedArgs::kNumber, WrappedArgs), &wrapped);
}

Handle FakeLibrary::create_client() {
    CreateArgs args{};
    CHECK_EQ(call_rm(args), 0);
    CHECK_EQ(args.status, 0u);
    return args.object;
}

Handle FakeLibrary::new_handle(Handle first) {
    std::lock_guard lock(mutex_);
    while (!used_.insert(first).second) first++;
    return first;
}

bool FakeLibrary::create(Handle parent, Handle object, uint32_t type, void *parameters,
                         size_t size) {
    std::vector<char> before(size);
    if (parameters) std::memcpy(before.data(), parameters, size);

    CreateArgs args{};
    args.client     = client_;
    args.parent     = parent;
    args.object     = object;
    args.type       = type;
    args.parameters = parameters;
    const bool done = call_rm(args) == 0 && args.status == 0;
    CHECK_EQ(args.client, client_);
    CHECK_EQ(args.parent, parent);
    CHECK_EQ(args.object, object);
    CHECK_EQ(args.type, type);
    CHECK_EQ(args.parameters, parameters);
    if (parameters) CHECK_EQ(std::memcmp(before.data(), parameters, size), 0);
    return done;
}

bool FakeLibrary::command(Handle object, uint32_t command, void *parameters, size_t size) {
    std::vector<char> before(size);
    if (parameters) std::memcpy(before.data(), parameters, size);

    ControlArgs args{};
    args.client          = client_;
    args.object          = object;
    args.command         = command;
    args.parameters      = parameters;
    args.parameters_size = static_cast<uint32_t>(size);
    const bool done      = call_rm(args) == 0 && args.status == 0;
    CHECK_EQ(args.object, object);
    CHECK_EQ(args.command, command);
    if (parameters) CHECK_EQ(std::memcmp(before.data(), parameters, size), 0);
    return done;
}

bool FakeLibrary::free(Handle object) {
    const FakeKernel::WorkingGpu gpu(process_.kernel); // Culkan waits for it when a context ends.

    FreeArgs args{};
    args.client     = client_;
    args.object     = object;
    process_.kernel.expect_free(client_, object);
    const bool done = call_rm(args) == 0 && args.status == 0;
    std::lock_guard lock(mutex_);
    used_.erase(object);
    return done;
}

void FakeLibrary::close(int file) {
    const FakeKernel::WorkingGpu gpu(process_.kernel);
    if (file == file_) process_.kernel.expect_free(client_, client_);
    process_.session.driver()->on_close(file);
    process_.kernel.close_for_program(file);
}

bool FakeLibrary::schedule(Handle object, uint32_t number) {
    ScheduleParameters parameters{1, 0, 0};
    const bool         is_old = process_.kernel.version < Version{575};
    return command(object, number, &parameters,
                   is_old ? sizeof(ScheduleParametersBefore575) : sizeof parameters);
}

// ---- Vulkan ----

FakeVulkan::FakeVulkan(Process &process, uint32_t gpu, bool has_doorbell)
    : FakeLibrary(process, Caller::Graphics),
      stays_inter_sm_(process.kernel.environment_variable("__GL_B9397F2F") == "0") {
    client_ = create_client();
    for (uint32_t i = 0; i < process_.kernel.gpus.size(); i++) {
        gpus_.push_back({i, new_handle(0xbeef0003), new_handle(0xbeef0004)});
        use_gpu(i);
        DeviceParameters parameters{i, {}};
        CHECK(create(client_, gpu_.device, kDevice, &parameters, sizeof parameters));
        CHECK(create(gpu_.device, gpu_.subdevice, kSubdevice));
        if (has_doorbell) CHECK(create(gpu_.subdevice, new_handle(0xbeefc360), kDoorbell));

        // This context is only for graphics. The driver needs it for itself.
        const Handle group = create_group();
        CHECK(save_depth_culling(create_channel(group, create_subcontext(group), 0)));
    }
    use_gpu(gpu);
}

Handle FakeVulkan::allocate_memory(const Memory &what) {
    const auto allocate = [&](Handle first, uint32_t owner, uint32_t flags) {
        AllocateMemoryArgs args{};
        args.client     = client_;
        args.parent     = gpu_.device;
        args.function   = kAllocateBySize;
        args.owner      = owner;
        args.memory     = new_handle(first);
        args.flags      = flags;
        args.attributes = what.attributes;
        args.size       = what.size;
        CHECK_EQ(call_rm(args), 0);
        CHECK_EQ(args.status, 0u);
        return args;
    };
    const AllocateMemoryArgs memory    = allocate(0x1, what.owner, 0);
    const AllocateMemoryArgs addresses = allocate(0xcab00000, client_, kOnlyReserve);
    {
        std::lock_guard lock(mutex_);
        addresses_[memory.memory] = addresses.memory;
    }
    const auto map = [&](auto args) {
        args.client = client_;
        args.device = gpu_.device;
        args.range  = addresses.memory;
        args.memory = memory.memory;
        args.size   = what.mapped ? what.mapped : memory.size;
        CHECK_EQ(call_rm(args), 0);
        CHECK_EQ(args.status, 0u);
    };
    if (process_.kernel.version < Version{580}) map(MapOnGpuArgsBefore580{});
    else map(MapOnGpuArgs{});
    return memory.memory;
}

void FakeVulkan::free_memory(Handle memory) {
    std::unique_lock lock(mutex_);
    const Handle     addresses = addresses_.extract(memory).mapped();
    lock.unlock();
    CHECK(free(addresses));
    CHECK(free(memory));
}

Handle FakeVulkan::create_group() {
    const Handle           group = new_handle(0xcef80000);
    ChannelGroupParameters parameters{0, 0, kVulkansAddressSpace, kGraphicsEngine, 0};
    CHECK(create(gpu_.device, group, kChannelGroup, &parameters, sizeof parameters));
    return group;
}

Handle FakeVulkan::create_subcontext(Handle group) {
    const Handle         subcontext = new_handle(0xcef00000);
    SubcontextParameters parameters{kVulkansAddressSpace, 0, 0};
    CHECK(create(group, subcontext, kSubcontext, &parameters, sizeof parameters));
    return subcontext;
}

Handle FakeVulkan::create_channel(Handle group, Handle subcontext, uint32_t flags) {
    const Handle      channel = new_handle(0xbeec0100);
    ChannelParameters parameters{};
    parameters.start.flags      = flags;
    parameters.start.subcontext = subcontext;
    CHECK(create(group, channel, kChannel, &parameters, sizeof parameters));
    CHECK(schedule(channel, kScheduleChannel));
    return channel;
}

bool FakeVulkan::save_depth_culling(Handle channel) {
    DepthCullingParameters parameters{client_, channel, 0x5a60000, kSaveDepthCulling};
    return command(gpu_.subdevice, kSetDepthCulling, &parameters, sizeof parameters);
}

FakeVulkan::Device FakeVulkan::create_device(const Options &options) {
    Device device;

    // The first group is only for graphics. The rules for sharing do not concern it.
    device.other_group = create_group();
    device.subcontexts.push_back(create_subcontext(device.other_group));
    CHECK(save_depth_culling(create_channel(device.other_group, device.subcontexts.back(), 0)));

    std::vector<Memory> pieces;
    if (options.switch_buffer) {
        // The driver rounds this up to three pages. The last such piece is the switch buffer.
        pieces.push_back({.size = 0x2200, .attributes = kContiguousOnGpu});
        pieces.push_back({.size = 0x2300, .attributes = kContiguousOnGpu});
    }
    // None of these is one, because something about each of them is different.
    pieces.push_back({.size = 0x2100, .attributes = kInSystemMemory});
    pieces.push_back({.size = 0x2100, .attributes = kContiguousOnGpu, .owner = client_});
    pieces.push_back({.size = 0x2100, .attributes = kContiguousOnGpu, .mapped = 0x1000});
    pieces.push_back({.size = 0x5000, .attributes = kContiguousOnGpu, .mapped = 0x3000});
    for (const Memory &piece : pieces) device.memory.push_back(allocate_memory(piece));

    device.group = create_group();
    device.starts.push_back(allocate_memory({.size = 0x20000, .attributes = kInSystemMemory}));
    for (int i = 0; i < 1 + options.more_memory; i++)
        device.memory.push_back(allocate_memory({.size = 0x40000, .attributes = kInSystemMemory}));
    free_memory(allocate_memory()); // The driver only needs this for a moment.

    // The driver would refuse a subcontext beside a channel that has none.
    const auto subcontext = [&]() -> Handle {
        if (options.channel_without_subcontext) return 0;
        device.subcontexts.push_back(create_subcontext(device.group));
        return device.subcontexts.back();
    };
    const Handle graphics = create_channel(device.group, subcontext(), 0);
    device.channels.push_back(graphics);
    CHECK(create(graphics, new_handle(0xbeec9097), kGraphics));
    if (options.early_depth_culling) CHECK(save_depth_culling(graphics));

    for (int i = 0; i < options.async_queues; i++) {
        // The memory for the next queues follows after a group that is not used.
        if (i > 0) {
            device.subcontexts.push_back(create_group());
            device.starts.push_back(
                allocate_memory({.size = 0x20000, .attributes = kInSystemMemory}));
        }
        const Handle channel = create_channel(device.group, subcontext(), kAsyncCompute);
        device.channels.push_back(channel);
        CHECK(create(channel, new_handle(0xbeec90c1), compute_type_of(process_.kernel.gpus[gpu_.number])));
        if (i == 0 && !options.early_depth_culling) CHECK(save_depth_culling(graphics));
    }
    InterruptionParameters parameters{1, device.group, 1, 0, 0, 0};
    CHECK(command(gpu_.subdevice, kSetInterruption, &parameters, sizeof parameters));

    // The driver selects a mode and a quota without a call that Culkan could see.
    process_.kernel.change_context(client_, device.group, [](FakeContext &context) {
        context.mode  = CULKAN_INTER_SM;
        context.quota = 22;
    });
    return device;
}

void FakeVulkan::start_queue(Device &device, size_t queue) {
    process_.kernel.change_context(client_, device.group, [this](FakeContext &context) {
        context.mode = stays_inter_sm_ ? CULKAN_INTER_SM : CULKAN_INTRA_SM;
    });
    free_memory(std::exchange(device.starts.at(queue), 0));
}

void FakeVulkan::destroy_device(const Device &device) {
    for (const Handle memory : device.starts)
        if (memory) free_memory(memory);
    for (const Handle channel : device.channels) CHECK(free(channel));
    for (const Handle subcontext : device.subcontexts) CHECK(free(subcontext));
    CHECK(free(device.group));
    CHECK(free(device.other_group));
    for (const Handle memory : device.memory) free_memory(memory);
}

// ---- CUDA ----

FakeCuda::FakeCuda(Process &process) : FakeLibrary(process, Caller::Cuda) {
    client_   = create_client();
    uvm_file_ = process_.kernel.open_for_program(kUvmPath);
    for (uint32_t i = 0; i < process_.kernel.gpus.size(); i++) {
        Gpu &gpu   = gpus_.emplace_back();
        gpu.device = new_handle(0x5c000002);
        DeviceParameters parameters{i, {}};
        CHECK(create(client_, gpu.device, kDevice, &parameters, sizeof parameters));
        gpu.subdevice = new_handle(0x5c000003);
        CHECK(create(gpu.device, gpu.subdevice, kSubdevice));
        gpu.address_space = new_handle(0x5c000007);
        CHECK(create(gpu.device, gpu.address_space, kAddressSpace));
    }
}

FakeCuda::Context FakeCuda::create_group(uint32_t gpu_number) {
    std::unique_lock lock(mutex_);
    Gpu             &gpu = gpus_.at(gpu_number);
    gpu.contexts++;
    if (!gpu.is_registered) {
        gpu.is_registered = true;
        RegisterAddressSpaceArgs args{process_.kernel.gpus[gpu_number].uuid, file_, client_,
                                      gpu.address_space, 0};
        CHECK_EQ(call(uvm_file_, RegisterAddressSpaceArgs::kRequest, &args), 0);
        CHECK_EQ(args.status, 0u);
    }
    lock.unlock();

    Context context;
    context.gpu   = gpu_number;
    context.group = new_handle(0x5c000012);
    ChannelGroupParameters for_group{0, 0, 0, kGraphicsEngine, 0};
    if (!create(gpu.device, context.group, kChannelGroup, &for_group, sizeof for_group))
        return context;
    SubcontextParameters for_subcontext{gpu.address_space, 1, 0};
    context.subcontext = new_handle(0x5c000013);
    context.works      = create(context.group, context.subcontext, kSubcontext, &for_subcontext,
                                sizeof for_subcontext);
    return context;
}

void FakeCuda::create_channels(Context &context) {
    if (!context.works) return;
    context.works  = false;
    const Gpu &gpu = gpus_.at(context.gpu);
    for (int i = 0; i < 8; i++)
        if (!create_channel(context, i % 2)) return;
    if (!schedule(context.group, kScheduleGroup)) return;

    // The channels for copies are none of Culkan's business.
    ChannelGroupParameters for_group{0, 0, gpu.address_space, kCopyEngine, 0};
    ChannelParameters      for_channel{};
    context.copy_group   = new_handle(0x5c00003b);
    const Handle channel = new_handle(0x5c00003d);
    if (!create(gpu.device, context.copy_group, kChannelGroup, &for_group, sizeof for_group) ||
        !create(context.copy_group, channel, kChannel, &for_channel, sizeof for_channel) ||
        !schedule(context.copy_group, kScheduleGroup))
        return;

    InterruptionParameters parameters{1, context.group, 0, 2, 0, 0};
    context.works = command(gpu.subdevice, kSetInterruption, &parameters, sizeof parameters);
}

bool FakeCuda::create_channel(Context &context, bool second_queue) {
    const Handle      channel = new_handle(0x5c000019);
    ChannelParameters parameters{};
    parameters.start.flags      = second_queue ? kSecondQueue : 0;
    parameters.start.subcontext = context.subcontext;
    if (!create(context.group, channel, kChannel, &parameters, sizeof parameters)) return false;
    context.channels.push_back(channel);
    return create(channel, new_handle(0x5c00001a), compute_type_of(process_.kernel.gpus[context.gpu]));
}

FakeCuda::Context FakeCuda::create_context(uint32_t gpu) {
    Context context = create_group(gpu);
    create_channels(context);
    return context;
}

void FakeCuda::destroy_context(Context &context) {
    for (const Handle channel : context.channels) CHECK(free(channel));
    free(context.subcontext);
    free(context.group);
    if (context.copy_group) free(context.copy_group);
    context.works = false;

    std::lock_guard lock(mutex_);
    Gpu            &gpu = gpus_.at(context.gpu);
    if (--gpu.contexts > 0 || keeps_address_spaces) return;

    gpu.is_registered = false;
    UnregisterAddressSpaceArgs args{process_.kernel.gpus[context.gpu].uuid, 0};
    CHECK_EQ(call(uvm_file_, UnregisterAddressSpaceArgs::kRequest, &args), 0);
    CHECK_EQ(args.status, 0u);
}

void FakeCuda::reopen_uvm() {
    close(uvm_file_);
    uvm_file_ = process_.kernel.open_for_program(kUvmPath);
    for (Gpu &gpu : gpus_) gpu.is_registered = false;
}

// The tests make some calls with arguments of their own.
template int FakeLibrary::call_rm(AllocateMemoryArgs &);
template int FakeLibrary::call_rm(CreateArgs &);
template int FakeLibrary::call_rm(WrappedArgs &);

} // namespace test

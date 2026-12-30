#include "drivers/rm/driver.h"

#include "core/log.h"
#include "core/session.h"
#include "drivers/rm/address_spaces.h"
#include "drivers/rm/objects.h"
#include "drivers/rm/program_call.h"
#include "drivers/rm/own_channel.h"

#include <atomic>
#include <map>
#include <mutex>
#include <utility>

namespace culkan::rm {
namespace {

// Did the driver do what a call asked for?
template <typename Args> bool succeeded(int result, const Args &args) {
    return result == 0 && args.status == 0;
}

// The parameters of a new object or of a command. Null if there are fewer than expected.
template <typename Parameters> Parameters *parameters_of(const CreateArgs &args) {
    const bool complete = args.parameters_size == 0 || args.parameters_size >= sizeof(Parameters);
    return complete ? static_cast<Parameters *>(args.parameters) : nullptr;
}
template <typename Parameters> Parameters *parameters_of(const ControlArgs &args) {
    const bool complete = args.parameters_size >= sizeof(Parameters);
    return complete ? static_cast<Parameters *>(args.parameters) : nullptr;
}

// Lets the driver create an object of CUDA, but in another channel group than CUDA has asked for.
int create_in(Handle group, ProgramCall &call, CreateArgs &args) {
    const Handle parent = std::exchange(args.parent, group);
    const int    result = call.pass_on();
    args.parent         = parent;
    return result;
}

// These select graphics contexts.
auto of_client(Handle client) {
    return [client](const GraphicsContext &context) { return context.client.handle == client; };
}
auto on_gpu(const Gpu &gpu) {
    return [&gpu](const GraphicsContext &context) { return context.gpu->record == &gpu; };
}
constexpr auto kAll = [](const GraphicsContext &) { return true; };

// Understands the calls of CUDA and Vulkan, and does what docs/architecture.md says about them under
// "Desktop and server GPUs" and "How a setting reaches the GPU".
class RmDriver final : public Driver {
public:
    RmDriver(Session &session, Platform &platform);

    int             on_call(const DriverCall &call) override;
    void            on_close(int file) override;
    void            partition_changed() override;
    PartitionStatus partition_status(const Gpu &gpu) override;

private:
    using State         = GraphicsContext::State;
    using OwnChannels = std::vector<std::shared_ptr<OwnChannel>>;

    // ---- What the program creates and frees ----
    int  on_create(ProgramCall &call, CreateArgs &args);
    void remember(const ProgramCall &call, const CreateArgs &args);
    void remember_group(const ProgramCall &call, const CreateArgs &args);
    int  on_free(ProgramCall &call, const FreeArgs &args);
    std::shared_ptr<OwnChannel> forget(Handle client, Handle object);

    // ---- Vulkan ----
    void on_vulkan_doorbell(const CreateArgs &args);
    void on_vulkan_channel(const CreateArgs &args);
    void on_vulkan_compute_object(const CreateArgs &args);
    void prepare_for_sharing(GraphicsContext &context);
    int  on_vulkan_command(ProgramCall &call, const ControlArgs &args);
    int  on_depth_culling(ProgramCall &call, Handle client, DepthCullingParameters &parameters);
    int  pass_on_quietly(ProgramCall &call, Handle client);
    int  on_vulkan_memory(ProgramCall &call, const AllocateMemoryArgs &args);
    template <typename Args> int on_vulkan_mapping(ProgramCall &call, const Args &args);

    // ---- CUDA ----
    int on_cuda_subcontext(ProgramCall &call, CreateArgs &args);
    int on_cuda_channel(ProgramCall &call, CreateArgs &args);
    int on_cuda_command(ProgramCall &call, ControlArgs &args);
    int on_cuda_start(ProgramCall &call, ControlArgs &args);
    int on_cuda_interruption(ProgramCall &call, ControlArgs &args);
    int on_register_address_space(ProgramCall &call, const RegisterAddressSpaceArgs &args);
    int on_unregister_address_space(ProgramCall &call, const UnregisterAddressSpaceArgs &args);

    std::optional<CudaGroup>       copy_of_group(Handle client, Handle group);
    std::optional<GraphicsContext> choose_context_for(const CudaGroup &cuda);
    bool   join(const GraphicsContext &target, const CudaGroup &cuda, ProgramCall &call,
                CreateArgs &args);
    Handle give_access(const GraphicsContext &target, const CudaGroup &cuda, Handle address_space);
    bool   still_exists(const GraphicsContext &context);

    // ---- The driver, the GPUs and their quotas ----
    void      check_version();
    void      keep_vulkan_in_inter_sm_mode();
    KnownGpu *gpu_of(ClientId client, Handle device);
    void      use(KnownGpu &gpu);
    template <typename Condition> OwnChannels own_channels(Condition matches);
    template <typename Condition> void          send_quota(Condition matches);

    Session      &session_;
    Platform     &platform_;
    Calls         calls_;
    AddressSpaces address_spaces_;

    std::once_flag    version_checked_;
    std::atomic<bool> supported_        = false;
    std::atomic<bool> vulkan_was_asked_ = false; // to stay in inter-SM mode

    // The files that on_close() has to look at, as one bit for each number modulo 64.
    std::atomic<uint64_t> files_in_use_ = 0;
    static uint64_t       bit_of(int file) { return uint64_t{1} << (file & 63); }

    // Protects everything below. It is never held during a driver call.
    std::mutex                   mutex_;
    Objects                      objects_;
    std::map<uint32_t, KnownGpu> gpus_; // by the driver's number
};

RmDriver::RmDriver(Session &session, Platform &platform)
    : session_(session), platform_(platform), calls_(platform), address_spaces_(calls_) {
    if (session.config.share) keep_vulkan_in_inter_sm_mode();
}

// Vulkan's driver would change to intra-SM mode as soon as the program uses async compute. In that mode,
// graphics can leave nothing for CUDA, and a kernel that uses more than 48 KiB of shared memory per block
// crashes the context. The driver reads this variable when the program creates a Vulkan instance.
void RmDriver::keep_vulkan_in_inter_sm_mode() {
    if (!vulkan_was_asked_.exchange(true)) platform_.set_environment("__GL_B9397F2F", "0");
}

// ---- Calls that arrive ----

int RmDriver::on_call(const DriverCall &driver_call) {
    if (driver_call.caller == Caller::Other)
        return platform_.driver_call(driver_call.file, driver_call.request, driver_call.arguments);

    ProgramCall call(driver_call, platform_);
    if (call.is_to_rm()) check_version();

    if (auto *args = call.rm_arguments<CreateArgs>()) return on_create(call, *args);
    if (auto *args = call.rm_arguments<FreeArgs>()) return on_free(call, *args);

    if (call.caller == Caller::Graphics) {
        if (auto *args = call.rm_arguments<ControlArgs>()) return on_vulkan_command(call, *args);
        if (auto *args = call.rm_arguments<AllocateMemoryArgs>())
            return on_vulkan_memory(call, *args);
        if (auto *args = call.rm_arguments<MapOnGpuArgs>()) return on_vulkan_mapping(call, *args);
        if (auto *args = call.rm_arguments<MapOnGpuArgsBefore580>())
            return on_vulkan_mapping(call, *args);
    } else {
        if (auto *args = call.rm_arguments<ControlArgs>()) return on_cuda_command(call, *args);
        if (auto *args = call.uvm_arguments<RegisterAddressSpaceArgs>())
            return on_register_address_space(call, *args);
        if (auto *args = call.uvm_arguments<UnregisterAddressSpaceArgs>())
            return on_unregister_address_space(call, *args);
    }
    return call.pass_on();
}

void RmDriver::on_close(int file) {
    if (!(files_in_use_ & bit_of(file))) return;

    std::vector<Handle> clients;
    {
        std::lock_guard lock(mutex_);
        for (const auto &[handle, client] : objects_.clients)
            if (client.file == file) clients.push_back(handle);
    }
    for (const Handle client : clients) forget(client, client);
    address_spaces_.forget(file);
}

// ---- What the program creates and frees ----

int RmDriver::on_create(ProgramCall &call, CreateArgs &args) {
    if (call.caller == Caller::Cuda) {
        if (args.type == kSubcontext) return on_cuda_subcontext(call, args);
        if (is_channel(args.type)) return on_cuda_channel(call, args);
    }
    const int result = call.pass_on();
    if (!succeeded(result, args)) return result;
    remember(call, args);
    if (call.caller == Caller::Graphics) send_quota(of_client(args.client));
    return result;
}

// Remembers a new object, if it is one that matters.
void RmDriver::remember(const ProgramCall &call, const CreateArgs &args) {
    if (args.type == kChannelGroup) return remember_group(call, args);

    std::lock_guard lock(mutex_);
    if (is_client(args.type)) {
        objects_.clients.insert_or_assign(args.object, Client{call.file, {}});
        files_in_use_ |= bit_of(call.file);
    } else if (args.type == kDevice) {
        Client     *client     = objects_.find_client(args.client);
        const auto *parameters = parameters_of<DeviceParameters>(args);
        if (!client || !parameters) return;
        Device device;
        device.gpu = parameters->gpu;
        client->devices.insert_or_assign(args.object, std::move(device));
    } else if (args.type == kSubdevice) {
        if (Device *device = objects_.find_device(args.client, args.parent))
            device->subdevice = args.object;
    } else if (call.caller == Caller::Graphics) {
        if (is_doorbell(args.type)) on_vulkan_doorbell(args);
        if (is_channel(args.type)) on_vulkan_channel(args);
        if (is_compute(args.type)) on_vulkan_compute_object(args);
    }
}

// A channel group is a context. Only those that can run graphics or kernels matter.
void RmDriver::remember_group(const ProgramCall &call, const CreateArgs &args) {
    const auto *parameters = parameters_of<ChannelGroupParameters>(args);
    if (!parameters || parameters->engine != kGraphicsEngine) return;

    const ClientId client{call.file, args.client};
    KnownGpu      *gpu = gpu_of(client, args.parent);
    if (!gpu) return;

    std::lock_guard lock(mutex_);
    if (call.caller == Caller::Graphics) {
        GraphicsContext context;
        context.gpu           = gpu;
        context.client        = client;
        context.device        = args.parent;
        context.group         = args.object;
        context.address_space = parameters->address_space;
        objects_.context_created(std::move(context));
    } else if (!parameters->address_space) {
        // This group is for kernels. Its address space comes with the subcontext.
        use(*gpu);
        CudaGroup cuda;
        cuda.gpu    = gpu;
        cuda.client = client;
        cuda.device = args.parent;
        cuda.group  = args.object;
        objects_.cuda_groups.push_back(std::move(cuda));
    }
}

int RmDriver::on_free(ProgramCall &call, const FreeArgs &args) {
    const std::shared_ptr<OwnChannel> channel_of_queue = forget(args.client, args.object);
    const int                           result           = call.pass_on();
    // The GPU has run the commands with which a queue starts, and they have selected a mode.
    if (channel_of_queue) channel_of_queue->send_with_mode();
    return result;
}

// This has to come before an object is freed. If the object is memory of one of Vulkan's queues, it
// returns Culkan's channel in the context of that queue.
std::shared_ptr<OwnChannel> RmDriver::forget(Handle client, Handle object) {
    Objects::Ended ended;
    {
        std::lock_guard lock(mutex_);
        ended = objects_.forget(client, object);
        for (const GraphicsContext &context : ended.graphics_contexts)
            if (context.state == State::Ready) context.gpu->record->sharing.graphics_gone();
        for (const CudaGroup &cuda : ended.cuda_groups)
            cuda.gpu->record->sharing.cuda_gone(cuda.id());
    }

    // The macro engine of the GPU must not be in a subcontext that ends, or it must not save its state there.
    for (const auto &channel : ended.channels_beside_cuda) channel->take_macro_engine();
    for (const auto &channel : ended.channels_left_to_cuda) channel->drop_macro_engine_state();

    // The GPU must not enter a context any more when Vulkan takes it apart.
    for (const GraphicsContext &context : ended.graphics_contexts)
        if (context.own_channel) context.own_channel->close();

    // CUDA does not know that it has a handle for Vulkan's group, which keeps the graphics context
    // alive. If CUDA frees its whole device or client, the driver frees this handle by itself.
    for (const CudaGroup &cuda : ended.cuda_groups)
        if (cuda.joined_group && object == cuda.group) calls_.free(cuda.client, cuda.joined_group);
    return ended.channel_of_queue;
}

// ---- Vulkan's contexts ----

// remember() calls the next four functions, and holds the lock in the meantime.

void RmDriver::on_vulkan_doorbell(const CreateArgs &args) {
    Client *client = objects_.find_client(args.client);
    if (!client) return;
    for (auto &[handle, device] : client->devices)
        if (device.subdevice == args.parent) device.doorbell_type = args.type;
}

void RmDriver::on_vulkan_channel(const CreateArgs &args) {
    GraphicsContext *context    = objects_.find_context(args.client, args.parent);
    const auto      *parameters = parameters_of<ChannelParametersStart>(args);
    if (!context || !parameters) return;

    const bool async_compute = (parameters->flags & kAsyncCompute) == kAsyncCompute;
    context->channels.insert_or_assign(args.object, Channel{args.type, async_compute});
    if (!parameters->subcontext) context->has_channel_without_subcontext = true;
}

// Lets CUDA join a context from now on, if that is wanted and possible.
void RmDriver::prepare_for_sharing(GraphicsContext &context) {
    Sharing    &sharing = context.gpu->record->sharing;
    const Chip *chip    = context.gpu->info.chip;

    const char *problem = nullptr;
    if (objects_.find_context_in_state(*context.gpu, State::Ready))
        problem = "it can already join another one";
    else if (!sharing.wanted()) problem = "sharing is off, or CUDA already runs on its own";
    else if (context.has_channel_without_subcontext) problem = "a channel has no subcontext";
    else if (context.saves_depth_culling) problem = "it already saves its depth-culling data";
    else if (chip->has_switch_buffer && !context.switch_buffer) problem = "it has no switch buffer";

    if (problem) {
        context.state = State::Unsuitable;
        log_info("CUDA cannot join the graphics context 0x%x, because %s", context.group, problem);
    } else {
        context.state = State::Ready;
        sharing.graphics_ready();
        log_info("CUDA can join the graphics context 0x%x", context.group);
    }
}

// On an async compute channel, this completes a queue. After the first one, the context is ready for CUDA and
// for a channel of Culkan. They come together, because Culkan has to clean up when CUDA leaves.
void RmDriver::on_vulkan_compute_object(const CreateArgs &args) {
    GraphicsContext *context = objects_.find_context_of_channel(args.client, args.parent);
    if (!context || !context->channels[args.parent].async_compute) return;
    objects_.queue_completed(*context);

    // Vulkan's driver only creates such a channel when the program creates a VkDevice.
    use(*context->gpu);
    if (context->state == State::Undecided) prepare_for_sharing(*context);

    const GpuInfo &gpu    = context->gpu->info;
    const Device  *device = objects_.find_device(args.client, context->device);
    if (context->own_channel || !supported_ || !gpu.chip || !device) return;
    context->own_channel = std::make_shared<RmOwnChannel>(
        RmOwnChannel::Place{.client        = context->client,
                            .device        = context->device,
                            .subdevice     = device->subdevice,
                            .group         = context->group,
                            .address_space = context->address_space,
                            .channel_type  = context->channels[args.parent].type,
                            .compute_type  = args.type,
                            .doorbell_type = device->doorbell_type,
                            .gpu_file      = context->gpu->file,
                            .gpu           = gpu.topology},
        calls_, session_.partition);
}

int RmDriver::on_vulkan_command(ProgramCall &call, const ControlArgs &args) {
    if (args.command == kSetDepthCulling)
        if (auto *parameters = parameters_of<DepthCullingParameters>(args))
            return on_depth_culling(call, args.client, *parameters);
    return changes_context(args.command) ? pass_on_quietly(call, args.client) : call.pass_on();
}

int RmDriver::on_depth_culling(ProgramCall &call, Handle client,
                               DepthCullingParameters &parameters) {
    const uint32_t mode = parameters.mode;
    if (mode == kSaveDepthCulling) {
        std::lock_guard  lock(mutex_);
        GraphicsContext *context = objects_.find_context_of_channel(client, parameters.channel);
        if (context && context->state == State::Ready) parameters.mode = kDropDepthCulling;
        else if (context) context->saves_depth_culling = true;
    }
    const int result = pass_on_quietly(call, client);
    parameters.mode  = mode;
    return result;
}

// Lets the driver change a graphics context. The GPU must not enter it in the meantime.
int RmDriver::pass_on_quietly(ProgramCall &call, Handle client) {
    const OwnChannels                         channels = own_channels(of_client(client));
    std::vector<std::unique_lock<std::mutex>> quiet;
    for (const auto &channel : channels) quiet.push_back(channel->keep_quiet());
    return call.pass_on();
}

int RmDriver::on_vulkan_memory(ProgramCall &call, const AllocateMemoryArgs &args) {
    const int result = call.pass_on();
    if (!succeeded(result, args) || args.function != kAllocateBySize) return result;
    if (!(args.flags & kOnlyReserve)) {
        const bool could_be_switch_buffer = args.owner == kOwnerIsGraphics &&
                                            args.size == SwitchBuffer::kSize &&
                                            (args.attributes & kWhereMask) == kContiguousOnGpu;
        std::lock_guard lock(mutex_);
        objects_.memory_allocated(args.client, args.parent, args.memory, could_be_switch_buffer);
    }
    send_quota(of_client(args.client));
    return result;
}

template <typename Args> int RmDriver::on_vulkan_mapping(ProgramCall &call, const Args &args) {
    const int result = call.pass_on();
    if (!succeeded(result, args)) return result;
    if (args.size == SwitchBuffer::kSize) {
        std::lock_guard lock(mutex_);
        objects_.memory_mapped(args.client, args.device, args.memory, args.address);
    }
    send_quota(of_client(args.client));
    return result;
}

// ---- CUDA's contexts ----

int RmDriver::on_cuda_subcontext(ProgramCall &call, CreateArgs &args) {
    const std::optional<CudaGroup> cuda = copy_of_group(args.client, args.parent);
    if (cuda && cuda->joined_group) return create_in(cuda->joined_group, call, args);

    const std::optional<GraphicsContext> target = cuda ? choose_context_for(*cuda) : std::nullopt;
    if (!target) return call.pass_on();

    if (join(*target, *cuda, call, args)) return 0;

    log_error("CUDA cannot join the graphics context 0x%x, so it runs on its own", target->group);
    // If Vulkan has closed the graphics context in the meantime, core/sharing.h knows the reason already.
    if (still_exists(*target))
        cuda->gpu->record->sharing.join_failed(cuda->id(), CULKAN_DRIVER_REFUSED);
    return call.pass_on();
}

// What is known about the group of a CUDA context. The copy can be used without the lock.
std::optional<CudaGroup> RmDriver::copy_of_group(Handle client, Handle group) {
    std::lock_guard  lock(mutex_);
    const CudaGroup *found = objects_.find_cuda_group(client, group);
    return found ? std::optional(*found) : std::nullopt;
}

// Returns the graphics context that a CUDA context should join, if core/sharing.h wants that.
std::optional<GraphicsContext> RmDriver::choose_context_for(const CudaGroup &cuda) {
    std::lock_guard        lock(mutex_);
    Sharing               &sharing = cuda.gpu->record->sharing;
    const GraphicsContext *ready   = objects_.find_context_in_state(*cuda.gpu, State::Ready);

    // As long as a graphics context is wanted, core/sharing.h thinks that CUDA starts first. But
    // there may be one that CUDA cannot join.
    const bool starts_first = sharing.wanted();
    if (sharing.cuda_starting(cuda.id()) && ready) {
        CudaGroup *found = objects_.find_cuda_group(cuda.client.handle, cuda.group);
        if (found && ready->switch_buffer) found->own_channel = ready->own_channel;
        return *ready;
    }
    if (starts_first && objects_.find_context_in_state(*cuda.gpu, State::Unsuitable))
        sharing.join_failed(cuda.id(), CULKAN_GRAPHICS_UNSUITABLE);
    log_info("CUDA's context 0x%x runs on its own", cuda.group);
    return std::nullopt;
}

// Creates CUDA's subcontext in a graphics context. Returns false if that fails.
bool RmDriver::join(const GraphicsContext &target, const CudaGroup &cuda, ProgramCall &call,
                    CreateArgs &args) {
    const auto  *parameters = parameters_of<SubcontextParameters>(args);
    const Handle group = parameters ? give_access(target, cuda, parameters->address_space) : 0;
    if (!group) return false;

    if (!succeeded(create_in(group, call, args), args)) {
        log_error("NVIDIA's driver refused CUDA's subcontext in the graphics context (status 0x%x)",
                  args.status);
        calls_.free(cuda.client, group);
        return false;
    }
    log_info("CUDA's context 0x%x joins the graphics context 0x%x", cuda.group, target.group);
    std::lock_guard lock(mutex_);
    if (CudaGroup *found = objects_.find_cuda_group(cuda.client.handle, cuda.group)) {
        found->joined_group      = group;
        found->joined_subcontext = args.object;
    }
    return true;
}

// Gives CUDA everything that it needs in a graphics context. Returns Vulkan's group as a handle in
// CUDA's client, or 0 if that fails.
Handle RmDriver::give_access(const GraphicsContext &target, const CudaGroup &cuda,
                             Handle address_space) {
    const Handle group = calls_.duplicate(cuda.client, cuda.device, target.client.handle, target.group,
                                          "give CUDA access to a graphics context");
    if (!group) return 0;

    // Not every chip has a switch buffer.
    const bool complete =
        !target.switch_buffer || address_spaces_.map_switch_buffer(target, cuda, address_space);

    // If Vulkan has closed the context in the meantime, its handles may already belong to new objects.
    if (complete && still_exists(target)) return group;
    calls_.free(cuda.client, group);
    return 0;
}

bool RmDriver::still_exists(const GraphicsContext &context) {
    std::lock_guard lock(mutex_);
    return objects_.find_context(context.number) != nullptr;
}

int RmDriver::on_cuda_channel(ProgramCall &call, CreateArgs &args) {
    const std::optional<CudaGroup> cuda       = copy_of_group(args.client, args.parent);
    auto                          *parameters = parameters_of<ChannelParametersStart>(args);
    if (!cuda || !cuda->joined_group || !parameters || !parameters->subcontext)
        return call.pass_on();

    const uint32_t flags = parameters->flags;
    parameters->flags    = flags | kAsyncCompute | kStartLater;
    const int result     = create_in(cuda->joined_group, call, args);
    parameters->flags    = flags;
    if (!succeeded(result, args)) return result;

    std::lock_guard lock(mutex_);
    if (CudaGroup *found = objects_.find_cuda_group(args.client, args.parent)) {
        found->joined_channels.insert(args.object);
        found->gpu->record->sharing.channel_joined(found->id());
    }
    return result;
}

int RmDriver::on_cuda_command(ProgramCall &call, ControlArgs &args) {
    if (args.command == kScheduleGroup) return on_cuda_start(call, args);
    if (args.command == kSetInterruption) return on_cuda_interruption(call, args);
    return call.pass_on();
}

// CUDA starts its group. Its channels are in Vulkan's group, so this starts them one by one.
int RmDriver::on_cuda_start(ProgramCall &call, ControlArgs &args) {
    const std::optional<CudaGroup> cuda = copy_of_group(args.client, args.object);
    if (!cuda || cuda->joined_channels.empty()) return call.pass_on();

    args.status = 0;
    for (const Handle channel : cuda->joined_channels) {
        const uint32_t status = calls_.start_channel_of_cuda(cuda->client, channel, args);
        if (args.status == 0) args.status = status;
    }
    // Vulkan's driver has selected a mode of its own while it created the context. This is the last
    // moment to replace it before it matters.
    for (const auto &channel : own_channels(on_gpu(*cuda->gpu->record))) channel->send_with_mode();
    return 0;
}

// CUDA selects how the GPU can interrupt its group. The driver looks for a channel in the group, and
// refuses if there is none. CUDA would then give up, so this reports success instead.
int RmDriver::on_cuda_interruption(ProgramCall &call, ControlArgs &args) {
    const auto *parameters = parameters_of<InterruptionParameters>(args);
    const auto  cuda = parameters ? copy_of_group(args.client, parameters->channel) : std::nullopt;
    if (!cuda || !cuda->joined_group) return call.pass_on();
    args.status = 0;
    return 0;
}

int RmDriver::on_register_address_space(ProgramCall                    &call,
                                        const RegisterAddressSpaceArgs &args) {
    const int result = call.pass_on();
    if (!succeeded(result, args)) return result;
    address_spaces_.add({call.file, args.gpu, {args.client_file, args.client}, args.address_space});
    files_in_use_ |= bit_of(call.file);
    return result;
}

int RmDriver::on_unregister_address_space(ProgramCall                      &call,
                                          const UnregisterAddressSpaceArgs &args) {
    address_spaces_.remove(call.file, args.gpu);
    return call.pass_on();
}

// ---- The driver, the GPUs and their quotas ----

void RmDriver::check_version() {
    std::call_once(version_checked_, [this] {
        const std::optional<Version> version = calls_.ask_version();
        if (!version) {
            log_error("NVIDIA's driver does not tell its version, so Culkan leaves it alone");
            return;
        }
        if (*version < kOldestVersion) {
            log_error("version %u of NVIDIA's driver is too old for Culkan, which needs %u or later",
                      version->front(), kOldestVersion.front());
            return;
        }
        if (*version > kNewestVersion)
            log_info("version %u of NVIDIA's driver is new to Culkan, which treats it like %u",
                     version->front(), kNewestVersion.front());
        calls_.set_version(*version);
        supported_ = true;
    });
}

// The GPU that a device belongs to. Returns null if the device has no subdevice yet, because that is
// what answers questions about the GPU.
KnownGpu *RmDriver::gpu_of(ClientId client, Handle device) {
    uint32_t number    = 0;
    Handle   subdevice = 0;
    {
        std::lock_guard lock(mutex_);
        const Device   *found = objects_.find_device(client.handle, device);
        if (!found || !found->subdevice) return nullptr;
        number    = found->gpu;
        subdevice = found->subdevice;
        if (const auto gpu = gpus_.find(number); gpu != gpus_.end()) return &gpu->second;
    }
    const Calls::GpuDescription description = calls_.describe_gpu(client, subdevice, number);

    // If another thread has been faster, this returns what that one has added.
    std::lock_guard lock(mutex_);
    return &gpus_.try_emplace(number, KnownGpu{description.info, description.file}).first->second;
}

// The program uses this GPU from now on. The caller holds the lock.
void RmDriver::use(KnownGpu &gpu) {
    if (gpu.record) return;
    gpu.record = &session_.add_gpu(gpu.info);
    if (!supported_) gpu.record->sharing.rule_out(CULKAN_UNKNOWN_DRIVER);
}

void RmDriver::partition_changed() {
    if (!session_.partition.requested()) return;
    keep_vulkan_in_inter_sm_mode(); // Quotas have no effect in the other one.
    send_quota(kAll);
}

Driver::PartitionStatus RmDriver::partition_status(const Gpu &gpu) {
    if (!supported_) return {CULKAN_INACTIVE, CULKAN_UNKNOWN_DRIVER};
    const OwnChannels channels = own_channels(on_gpu(gpu));
    bool              waiting  = channels.empty();
    for (const auto &channel : channels) {
        const PartitionStatus status = channel->status();
        if (status.state == CULKAN_INACTIVE) return status;
        waiting = waiting || status.state == CULKAN_WAITING;
    }
    return {waiting ? CULKAN_WAITING : CULKAN_ACTIVE, CULKAN_NO_REASON};
}

// Culkan's channels in all graphics contexts that match. They can be used without the lock.
template <typename Condition> RmDriver::OwnChannels RmDriver::own_channels(Condition matches) {
    std::lock_guard lock(mutex_);
    OwnChannels     channels;
    for (const GraphicsContext &context : objects_.graphics_contexts)
        if (context.own_channel && matches(context)) channels.push_back(context.own_channel);
    return channels;
}

template <typename Condition> void RmDriver::send_quota(Condition matches) {
    for (const auto &channel : own_channels(matches)) channel->send();
}

} // namespace

std::unique_ptr<Driver> make_driver(Session &session, Platform &platform) {
    return std::make_unique<RmDriver>(session, platform);
}

} // namespace culkan::rm

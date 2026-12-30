#include "drivers/nvgpu/driver.h"

#include "core/log.h"
#include "core/session.h"
#include "drivers/nvgpu/objects.h"
#include "drivers/nvgpu/structures.h"
#include "platform/platform.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <mutex>
#include <utility>
#include <vector>

namespace culkan::nvgpu {
namespace {

using ContextPointer = std::shared_ptr<GraphicsContext>;

// Vulkan's driver sets a channel up with its first submissions there. It may also select a mode when the program
// uses async compute for the first time. In the recording of a real program, that is the fifth submission, and
// it may come later in others.
constexpr unsigned kFirstSubmissions = 16;

// After how many more of Vulkan's submissions Culkan repeats its setting.
constexpr unsigned kRepeats = 4;

// Null if the program has not passed any arguments. The driver refuses such a call.
template <typename Args> const Args *arguments_of(const DriverCall &call) {
    return static_cast<const Args *>(call.arguments);
}

class NvgpuDriver final : public Driver {
public:
    NvgpuDriver(Session &session, Platform &platform);

    int             on_call(const DriverCall &call) override;
    void            on_close(int file) override;
    void            partition_changed() override;
    PartitionStatus partition_status(const Gpu &gpu) override;

private:
    int pass_on(const DriverCall &call) { return pass_on_to(call.file, call); }
    int pass_on_to(int file, const DriverCall &call);
    int pass_on_quietly(const DriverCall &call);

    // ---- What the program creates ----
    int on_create_address_space(const DriverCall &call);
    int on_create_group(const DriverCall &call);
    int on_create_channel(const DriverCall &call);
    int on_set_address_space(const DriverCall &call);

    std::shared_ptr<ControlFile>             control_file(int file);
    template <typename T> std::shared_ptr<T> remember(int file, T object);
    std::vector<ContextPointer>              forget(int file);

    // ---- Vulkan ----
    int  on_set_depth_culling(const DriverCall &call);
    int  on_create_object(const DriverCall &call);
    int  on_map_on_gpu(const DriverCall &call);
    int  on_submit(const DriverCall &call);
    void add_context(const Channel &channel);
    void end_context(const ContextPointer &context);
    void leave(const ContextPointer &context);

    // ---- CUDA ----
    int on_add_channel(const DriverCall &call);
    int on_remove_channel(const DriverCall &call);
    int remove_from_context(const DriverCall &call, Channel &channel, const ContextPointer &context);
    int on_set_interruption(const DriverCall &call);
    int on_cache_call(const DriverCall &call);

    ContextPointer context_to_join(const std::shared_ptr<Group> &group, const Channel &channel,
                                   uint32_t subcontext);
    bool           is_for_kernels(const std::shared_ptr<Group> &group, uint32_t subcontext) const;
    void           start_cuda(Group &group);
    ContextPointer largest_context() const;
    bool           join(int file, Channel &channel, const std::shared_ptr<Group> &group,
                        const ContextPointer &context);
    size_t channels_in(const ContextPointer &context, uint32_t subcontext) const;
    bool   needs_macro_engine_to_leave(const Channel &channel) const;
    bool   forget_if_empty(CudaGroup &cuda, const ContextPointer &context, uint32_t subcontext);
    bool   map_switch_buffer(AddressSpace &space, const GraphicsContext &context);
    std::optional<uint32_t> subcontext_for(const Channel &channel, CudaGroup &cuda,
                                           const GraphicsContext &context);

    void                        keep_vulkan_in_inter_sm_mode();
    void                        look_at_gpu();
    Gpu                        &gpu();
    std::vector<ContextPointer> contexts();
    bool                        exists(const ContextPointer &context) const;

    Session    &session_;
    Platform   &platform_;
    const Calls calls_;

    // What kind of GPU this is. Most programs never use it, and it may be asleep, so this is not known before
    // look_at_gpu().
    std::once_flag    looked_;
    Calls::Igpu       igpu_;
    std::atomic<bool> supported_ = false; // Is it known, and does Culkan support it?

    std::atomic<bool> vulkan_was_asked_ = false; // to stay in inter-SM mode

    // Protects everything below, except for Objects::may_contain(). It is never held during a driver
    // call.
    std::mutex                  mutex_;
    Gpu                        *gpu_ = nullptr; // the session's record of it. Use gpu() instead.
    Objects                     objects_;
    std::vector<ContextPointer> contexts_; // the graphics contexts, the oldest first
    ContextPointer              shared_;   // the one that CUDA joins, or null if it has not yet
    CudaContext                 cuda_contexts_so_far_ = 0;

    // Protects AddressSpace::switch_buffer. It is held during the driver calls for that.
    std::mutex switch_buffer_mutex_;
};

NvgpuDriver::NvgpuDriver(Session &session, Platform &platform)
    : session_(session), platform_(platform), calls_(platform) {
    if (session.config.share) keep_vulkan_in_inter_sm_mode();
}

// Vulkan's driver would change to intra-SM mode as soon as the program uses async compute. In that mode,
// graphics can leave nothing for CUDA, a kernel that uses more than 48 KiB of shared memory per block hangs the
// GPU, and quotas have no effect.
//
// The driver reads the variable when the program creates a Vulkan instance. That can be before anybody has asked
// what kind of GPU this is.
void NvgpuDriver::keep_vulkan_in_inter_sm_mode() {
    if (!vulkan_was_asked_.exchange(true)) platform_.set_environment("__GL_B9397F2F", "0");
}

// ---- Calls that arrive ----

int NvgpuDriver::on_call(const DriverCall &call) {
    const auto request = static_cast<uint32_t>(call.request); // The upper half has no meaning.
    if (request == kDescribeGpu) {
        // CUDA and Vulkan begin with this question. So the program uses the GPU from now on.
        look_at_gpu();
        std::lock_guard lock(mutex_);
        gpu();
    }
    if (!supported_) return pass_on(call);
    switch (request) {
    case kCreateAddressSpace: return on_create_address_space(call);
    case kCreateGroup: return on_create_group(call);
    case kCreateChannel: return on_create_channel(call);
    case kSetAddressSpace: return on_set_address_space(call);
    case kAddChannel: return on_add_channel(call);
    case kRemoveChannel: return on_remove_channel(call);
    case kCreateObject: return on_create_object(call);
    case kSetDepthCulling: return on_set_depth_culling(call);
    case kSetInterruption: return on_set_interruption(call);
    case kSetCacheWays:
    case kGetCacheWays:
    case kSetCachePromotion: return on_cache_call(call);
    case kMapOnGpu: return on_map_on_gpu(call);
    case kSubmit: return on_submit(call);
    default: return pass_on(call);
    }
}

int NvgpuDriver::pass_on_to(int file, const DriverCall &call) {
    return platform_.driver_call(file, call.request, call.arguments);
}

// Passes on a call with which the driver changes the context that a channel is in. Our own channel in
// that context does nothing meanwhile.
int NvgpuDriver::pass_on_quietly(const DriverCall &call) {
    std::unique_lock lock(mutex_);
    const auto       channel = objects_.find<Channel>(call.file);
    const auto       context = channel ? channel->context() : nullptr;
    lock.unlock();
    if (!context) return pass_on(call);
    const auto quiet = context->own_channel.keep_quiet();
    return pass_on(call);
}

// ---- What the program creates ----

int NvgpuDriver::on_create_address_space(const DriverCall &call) {
    const auto *args   = arguments_of<CreateAddressSpaceArgs>(call);
    const int   result = pass_on(call);
    if (result < 0 || !args) return result;
    std::lock_guard lock(mutex_);
    remember(args->file, AddressSpace{args->file, control_file(call.file)});
    return result;
}

int NvgpuDriver::on_create_group(const DriverCall &call) {
    const auto *args   = arguments_of<CreateGroupArgs>(call);
    const int   result = pass_on(call);
    if (result < 0 || !args) return result;
    std::lock_guard lock(mutex_);
    const auto      control = control_file(call.file);
    remember(args->file, Group{args->file, control, std::exchange(control->new_switch_buffer, nullptr)});
    return result;
}

int NvgpuDriver::on_create_channel(const DriverCall &call) {
    const auto *args     = arguments_of<CreateChannelArgs>(call);
    const int   run_list = args ? args->run_list : 0; // The new file takes its place.
    const int   result   = pass_on(call);
    if (result < 0 || !args) return result;
    std::lock_guard lock(mutex_);
    remember(args->file, Channel{control_file(call.file), run_list});
    return result;
}

int NvgpuDriver::on_set_address_space(const DriverCall &call) {
    const auto *args   = arguments_of<SetAddressSpaceArgs>(call);
    const int   result = pass_on(call);
    if (result < 0 || !args) return result;
    std::lock_guard lock(mutex_);
    if (const auto channel = objects_.find<Channel>(args->channel))
        channel->address_space = objects_.find<AddressSpace>(call.file);
    return result;
}

std::shared_ptr<ControlFile> NvgpuDriver::control_file(int file) {
    if (const auto known = objects_.find<ControlFile>(file)) return known;
    return remember(file, ControlFile{});
}

template <typename T> std::shared_ptr<T> NvgpuDriver::remember(int file, T object) {
    // If there was an older file with this number, it was closed without our notice. The other files of
    // its graphics context may be gone too, so our channel in there has to stay.
    forget(file);
    return objects_.add(file, std::move(object));
}

// ---- What the program closes ----

void NvgpuDriver::on_close(int file) {
    if (!objects_.may_contain(file)) return;

    std::unique_lock     lock(mutex_);
    const auto           channel = objects_.find<Channel>(file);
    const ContextPointer left    = channel && needs_macro_engine_to_leave(*channel) ? channel->joined : nullptr;
    const std::vector<ContextPointer> ended = forget(file);
    lock.unlock();
    if (left) left->own_channel.take_macro_engine();
    for (const auto &context : ended) leave(context);
}

// Forgets what a file stands for. Returns the graphics contexts that have ended because of that: Vulkan
// can start to take one apart with any of its files.
std::vector<ContextPointer> NvgpuDriver::forget(int file) {
    const auto channel = objects_.find<Channel>(file);
    const auto group   = objects_.find<Group>(file);

    std::vector<ContextPointer> ended;
    for (const auto &context : contexts_)
        if (context->place.group == file || context->place.address_space == file ||
            (channel && !channel->joined && channel->context() == context))
            ended.push_back(context);
    for (const auto &context : ended) end_context(context);

    objects_.remove(file);
    if (channel && channel->joined) {
        // The driver deletes the subcontext together with its last channel.
        forget_if_empty(*channel->group->cuda, channel->joined, channel->subcontext);
    }
    if (group && group->cuda) gpu().sharing.cuda_gone(group->cuda->number);
    return ended;
}

// ---- Vulkan ----

// A channel gets a buffer for depth culling. Only Vulkan does that, so this tells whose control file it
// is. It happens right after Vulkan has created its first channel.
//
// Whenever the GPU leaves the context, it would save its depth-culling data there, through Vulkan's address
// space. If CUDA was still in the context when Vulkan had left it, that would be a fault. So the data is
// dropped instead if CUDA may join. The GPU then builds it up again, which only takes some time.
int NvgpuDriver::on_set_depth_culling(const DriverCall &call) {
    auto *const    args = static_cast<SetDepthCullingArgs *>(call.arguments);
    const uint32_t mode = args ? args->mode : 0;
    if (args && session_.config.share) args->mode = kDropDepthCulling;
    const int result = pass_on_quietly(call);
    if (args) args->mode = mode;
    if (result < 0) return result;
    std::lock_guard lock(mutex_);
    if (const auto channel = objects_.find<Channel>(call.file)) channel->control->of_vulkan = true;
    return result;
}

// A channel gets the object that runs its work. After that, it is ready for use.
int NvgpuDriver::on_create_object(const DriverCall &call) {
    const int result = pass_on_quietly(call);
    if (result < 0) return result;

    std::unique_lock lock(mutex_);
    const auto       channel = objects_.find<Channel>(call.file);
    if (!channel || !channel->group) return result;
    if (channel->control->of_vulkan && channel->is_async_compute() && !channel->context())
        add_context(*channel);
    const auto context = channel->context();
    lock.unlock();
    if (context) context->own_channel.send();
    return result;
}

// Vulkan has set up the first async compute channel in a group.
void NvgpuDriver::add_context(const Channel &channel) {
    if (!channel.address_space) return;
    Group &group   = *channel.group;
    group.graphics = std::make_shared<GraphicsContext>(
        NvgpuOwnChannel::Place{.group         = group.file,
                               .address_space = channel.address_space->file,
                               .run_list      = channel.run_list,
                               .compute_type  = igpu_.compute_type,
                               .gpu           = igpu_.info.topology},
        group.switch_buffer, calls_, session_.partition);
    contexts_.push_back(group.graphics);
    gpu().sharing.graphics_ready();
    log_info("CUDA can join the graphics context %d", group.file);
    if (group.switch_buffer)
        log_debug("its switch buffer is at 0x%llx",
                  static_cast<unsigned long long>(group.switch_buffer->mapping.address));
}

// Vulkan is about to take a graphics context apart. Our channel has to be closed before that happens.
void NvgpuDriver::end_context(const ContextPointer &context) {
    std::erase(contexts_, context);
    if (shared_ && shared_ != context) return; // CUDA has joined another one, which is still there.
    shared_ = nullptr;
    gpu().sharing.graphics_gone();
    if (!contexts_.empty()) gpu().sharing.graphics_ready();
}

// The next step after end_context(), without the lock. The GPU must not enter the context any more. And if CUDA stays
// in there, the macro engine must not save its state in Vulkan's memory any more.
void NvgpuDriver::leave(const ContextPointer &context) {
    std::unique_lock lock(mutex_);
    const auto       contexts_of_cuda =
        objects_.count<Group>([&](const Group &group) { return group.cuda && group.cuda->joined == context; });
    lock.unlock();
    if (context->switch_buffer && contexts_of_cuda > 0) context->own_channel.drop_macro_engine_state();
    context->own_channel.close();
}

// Vulkan maps memory. If the program has a queue for async compute, its driver needs a switch buffer, and maps
// that right before it creates the group for the queue. Nothing but the size tells it from other memory.
int NvgpuDriver::on_map_on_gpu(const DriverCall &call) {
    const auto *args   = arguments_of<MapOnGpuArgs>(call);
    const int   result = pass_on(call);
    if (result < 0 || !args || !session_.config.share) return result;

    std::unique_lock lock(mutex_);
    const auto       space     = objects_.find<AddressSpace>(call.file);
    const bool       of_vulkan = space && space->control->of_vulkan;
    lock.unlock();
    if (!of_vulkan || platform_.size_of(args->memory) != SwitchBuffer::kSize) return result;

    auto buffer = std::make_shared<SwitchBuffer>(platform_, *args);
    lock.lock();
    std::swap(space->control->new_switch_buffer, buffer);
    lock.unlock(); // This has to come before `buffer` closes the file of an older one.
    return result;
}

// Vulkan gives commands to the GPU. With the first ones on a channel, its driver may replace the mode and the
// quota, so this sends ours again. The GPU may run ours first, because they are on another channel. So this
// repeats them after some of Vulkan's next submissions, too.
int NvgpuDriver::on_submit(const DriverCall &call) {
    const int result = pass_on(call);
    if (result < 0) return result;

    std::unique_lock lock(mutex_);
    const auto       channel = objects_.find<Channel>(call.file);
    const auto       context = channel ? channel->context() : nullptr;
    if (!context) return result;
    if (channel->submissions++ < kFirstSubmissions) context->repeats = kRepeats;
    const bool repeat = context->repeats > 0;
    if (repeat) context->repeats--;
    lock.unlock();

    if (repeat) context->own_channel.send_with_mode();
    else context->own_channel.catch_up();
    return result;
}

// ---- CUDA ----

// A channel is put into a group. If it is one of CUDA's compute channels, it goes to Vulkan's group
// instead.
int NvgpuDriver::on_add_channel(const DriverCall &call) {
    const auto *args = arguments_of<AddChannelArgs>(call);
    if (!args) return pass_on(call);

    std::unique_lock lock(mutex_);
    const auto       channel = objects_.find<Channel>(args->channel);
    const auto       group   = objects_.find<Group>(call.file);
    const auto       context =
        channel && group ? context_to_join(group, *channel, args->subcontext) : nullptr;
    lock.unlock();
    if (context && join(args->channel, *channel, group, context)) return 0;

    const int result = pass_on(call);
    if (result < 0 || !channel) return result;
    lock.lock();
    channel->group      = group;
    channel->subcontext = args->subcontext;
    return result;
}

// Returns the graphics context that a channel should join, or null if it should go where the program
// wants it.
ContextPointer NvgpuDriver::context_to_join(const std::shared_ptr<Group> &group, const Channel &channel,
                                            uint32_t subcontext) {
    if (!is_for_kernels(group, subcontext) || !channel.address_space) return nullptr;
    if (!group->cuda) start_cuda(*group);
    const auto &context  = group->cuda->joined;
    const bool  possible = exists(context) && context->place.run_list == channel.run_list;
    return possible ? context : nullptr;
}

// Is a channel in this group and subcontext one of CUDA's for its kernels? These never use the first
// subcontext. CUDA's copy channels do, and they have groups of their own. Vulkan's async compute
// channels do not either, but they are in a group with graphics channels, which do.
bool NvgpuDriver::is_for_kernels(const std::shared_ptr<Group> &group, uint32_t subcontext) const {
    if (group->control->of_vulkan || subcontext == kGraphicsSubcontext) return false;
    return objects_.count<Channel>([&](const Channel &other) {
        return other.group == group && other.subcontext == kGraphicsSubcontext;
    }) == 0;
}

// CUDA has created a context, and is about to put the first channel into its group.
void NvgpuDriver::start_cuda(Group &group) {
    group.cuda = std::make_shared<CudaGroup>(CudaGroup{.number = ++cuda_contexts_so_far_});
    if (!gpu().sharing.cuda_starting(group.cuda->number)) {
        log_info("CUDA's context %d runs on its own", group.file);
        return;
    }
    if (!shared_) shared_ = largest_context();
    group.cuda->joined = shared_;
    log_info("CUDA's context %d joins the graphics context %d", group.file, shared_->place.group);
}

// If the program has several Vulkan devices, the one with the most channels probably does the most.
ContextPointer NvgpuDriver::largest_context() const {
    return *std::ranges::max_element(contexts_, {}, [this](const ContextPointer &context) {
        return objects_.count<Channel>(
            [&](const Channel &channel) { return channel.context() == context; });
    });
}

// Puts a channel of CUDA into a graphics context, in a subcontext with CUDA's address space. If the
// driver refuses that, this CUDA context runs on its own from then on.
bool NvgpuDriver::join(int file, Channel &channel, const std::shared_ptr<Group> &group,
                       const ContextPointer &context) {
    CudaGroup                    &cuda       = *group->cuda;
    const std::optional<uint32_t> subcontext = subcontext_for(channel, cuda, *context);
    const bool joined = subcontext && calls_.add_channel(context->place.group, file, *subcontext);

    std::unique_lock lock(mutex_);
    if (joined) {
        channel.group      = group;
        channel.joined     = context;
        channel.subcontext = *subcontext;
        gpu().sharing.channel_joined(cuda.number);
        return true;
    }
    log_error("CUDA cannot join the graphics context %d, so it runs on its own", context->place.group);
    cuda.joined = nullptr;
    // If Vulkan has started to take the context apart, core/sharing.h knows the reason already.
    if (exists(context)) gpu().sharing.join_failed(cuda.number, CULKAN_DRIVER_REFUSED);
    const bool unused = subcontext && forget_if_empty(cuda, context, *subcontext) && exists(context);
    lock.unlock();
    if (unused) calls_.delete_subcontext(context->place.group, *subcontext);
    return false;
}

std::optional<uint32_t> NvgpuDriver::subcontext_for(const Channel &channel, CudaGroup &cuda,
                                                    const GraphicsContext &context) {
    std::unique_lock lock(mutex_);
    const auto       address_space = channel.address_space;
    const auto       known         = cuda.subcontexts.find(address_space);
    if (known != cuda.subcontexts.end()) return known->second;
    lock.unlock();

    if (!map_switch_buffer(*address_space, context)) return std::nullopt;
    const auto created = calls_.create_subcontext(context.place.group, address_space->file);
    if (!created) return std::nullopt;

    lock.lock();
    const uint32_t used = cuda.subcontexts.try_emplace(address_space, *created).first->second;
    lock.unlock();
    // Another thread may have been faster.
    if (used != *created) calls_.delete_subcontext(context.place.group, *created);
    return used;
}

// Maps the switch buffer of a graphics context into an address space of CUDA, if it is not there already. CUDA
// keeps its address space when it destroys a context, so another one may still have an old buffer.
bool NvgpuDriver::map_switch_buffer(AddressSpace &space, const GraphicsContext &context) {
    const auto &buffer = context.switch_buffer;
    if (!buffer) return true;

    std::lock_guard lock(switch_buffer_mutex_);
    if (space.switch_buffer == buffer) return true;
    if (const auto old = std::exchange(space.switch_buffer, nullptr))
        calls_.unmap_there(space.file, old->mapping.address, SwitchBuffer::kSize);
    if (!calls_.map_there_too(space.file, buffer->mapping, SwitchBuffer::kSize)) return false;
    space.switch_buffer = buffer;
    return true;
}

// How many channels of CUDA are in a subcontext?
size_t NvgpuDriver::channels_in(const ContextPointer &context, uint32_t subcontext) const {
    return objects_.count<Channel>([&](const Channel &channel) {
        return channel.joined == context && channel.subcontext == subcontext;
    });
}

// Is this channel of CUDA the last one in its subcontext? If the macro engine of the GPU saves its state, it must
// then leave the subcontext before the channel does.
bool NvgpuDriver::needs_macro_engine_to_leave(const Channel &channel) const {
    return channel.joined && channel.joined->switch_buffer && channels_in(channel.joined, channel.subcontext) == 1;
}

// Forgets a subcontext of CUDA if none of its channels is left. Returns true if that is so.
bool NvgpuDriver::forget_if_empty(CudaGroup &cuda, const ContextPointer &context, uint32_t subcontext) {
    if (channels_in(context, subcontext) > 0) return false;
    std::erase_if(cuda.subcontexts, [&](const auto &entry) { return entry.second == subcontext; });
    return true;
}

// A channel is taken out of its group.
int NvgpuDriver::on_remove_channel(const DriverCall &call) {
    const auto *args = arguments_of<RemoveChannelArgs>(call);

    std::unique_lock lock(mutex_);
    // Sound cards have a call with the same number, so make sure that this file is a group.
    const bool is_group = args && objects_.find<Group>(call.file);
    const auto channel  = is_group ? objects_.find<Channel>(*args) : nullptr;
    const auto context  = channel ? channel->context() : nullptr;
    const bool usable   = exists(context);
    if (channel && channel->joined) {
        // CUDA names its own group, but the channel is in Vulkan's. After Vulkan has taken that apart,
        // there is no file for it any more. Then the channel stays there until CUDA closes it.
        const bool is_last = needs_macro_engine_to_leave(*channel);
        lock.unlock();
        if (is_last) context->own_channel.take_macro_engine();
        return usable ? remove_from_context(call, *channel, context) : 0;
    }
    if (usable) end_context(context); // Vulkan takes it apart, and starts with this channel.
    lock.unlock();
    if (usable) leave(context);
    return pass_on(call);
}

int NvgpuDriver::remove_from_context(const DriverCall &call, Channel &channel,
                                     const ContextPointer &context) {
    const int        result = pass_on_to(context->place.group, call);
    std::unique_lock lock(mutex_);
    if (result < 0) return exists(context) ? result : 0; // Vulkan may have been faster.

    const auto     group      = std::exchange(channel.group, nullptr);
    const uint32_t subcontext = channel.subcontext;
    channel.joined            = nullptr;
    const bool last = group && forget_if_empty(*group->cuda, context, subcontext) && exists(context);
    lock.unlock();
    // The driver only deletes an empty subcontext by itself if its last channel is closed.
    if (last) calls_.delete_subcontext(context->place.group, subcontext);
    return result;
}

// CUDA selects how its kernels can be interrupted. It wants that to be possible after every instruction, but
// beside graphics, the driver only allows it between two blocks, and Vulkan's driver has selected that already.
// CUDA would give up if it knew, so it is told that this has worked.
int NvgpuDriver::on_set_interruption(const DriverCall &call) {
    std::unique_lock lock(mutex_);
    const auto       channel = objects_.find<Channel>(call.file);
    const bool       joined  = channel && channel->joined;
    lock.unlock();
    return joined ? 0 : pass_on_quietly(call);
}

// CUDA selects how its group uses the GPU's cache. If all of its channels have joined Vulkan's group,
// its own is empty. The driver would then use memory that such a group does not have, so the call goes
// to Vulkan's group. CUDA can live with it if that refuses.
int NvgpuDriver::on_cache_call(const DriverCall &call) {
    std::unique_lock lock(mutex_);
    const auto       group   = objects_.find<Group>(call.file);
    const auto       context = group && group->cuda ? group->cuda->joined : nullptr;
    const auto       stayed  = [&](const Channel &channel) {
        return channel.group == group && !channel.joined;
    };
    const bool empty  = context && objects_.count<Channel>(stayed) == 0;
    const bool usable = exists(context);
    lock.unlock();

    if (!empty) return pass_on(call);
    if (usable) pass_on_to(context->place.group, call);
    return 0;
}

// ---- The GPU, and all graphics contexts on it ----

void NvgpuDriver::look_at_gpu() {
    std::call_once(looked_, [this] {
        igpu_      = calls_.describe_gpu();
        supported_ = igpu_.info.chip != nullptr;
    });
}

// The GPU counts as used after this. The caller holds the lock.
Gpu &NvgpuDriver::gpu() {
    if (!gpu_) gpu_ = &session_.add_gpu(igpu_.info);
    return *gpu_;
}

std::vector<ContextPointer> NvgpuDriver::contexts() {
    std::lock_guard lock(mutex_);
    return contexts_;
}

// Can the context still be used? After Vulkan has begun to take it apart, its files may be closed.
bool NvgpuDriver::exists(const ContextPointer &context) const {
    return std::ranges::find(contexts_, context) != contexts_.end();
}

// ---- Partitioning ----

void NvgpuDriver::partition_changed() {
    if (!session_.partition.requested()) return;
    look_at_gpu();
    if (!supported_) return;
    keep_vulkan_in_inter_sm_mode();
    for (const auto &context : contexts()) context->own_channel.send();
}

Driver::PartitionStatus NvgpuDriver::partition_status(const Gpu &) {
    const std::vector<ContextPointer> all    = contexts();
    bool                              active = !all.empty();
    for (const auto &context : all) {
        const PartitionStatus status = context->own_channel.status();
        if (status.state == CULKAN_INACTIVE) return status;
        active = active && status.state == CULKAN_ACTIVE;
    }
    return {active ? CULKAN_ACTIVE : CULKAN_WAITING, CULKAN_NO_REASON};
}

} // namespace

std::unique_ptr<Driver> make_driver(Session &session, Platform &platform) {
    return std::make_unique<NvgpuDriver>(session, platform);
}

} // namespace culkan::nvgpu

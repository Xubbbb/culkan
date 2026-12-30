#include "fake_nvgpu.h"

#include "test.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>

using namespace culkan;
using namespace culkan::nvgpu;

namespace test {
namespace {

constexpr uint32_t kComputeType      = 0xc7c0;
constexpr uint32_t kSubcontexts      = 64;
constexpr uint64_t kMostMemory       = 0x10000; // for one mapping. Its address is a multiple of this.
constexpr uint32_t kAtAnyInstruction = 4;       // NVGPU_COMPUTE_PREEMPTION_MODE_CILP
constexpr uint32_t kWriteWhenIdle    = 1u | 1u << 20;
constexpr uint32_t kStartForVulkan   = 0x4020487b; // NVGPU_IOCTL_CHANNEL_ALLOC_GPFIFO_EX
constexpr uint32_t kFirstMacro       = 0x3800;     // CALL_MME_MACRO. Each macro has two methods.

int refuse_with(int error) {
    errno = error;
    return -1;
}

// Something has happened that must not happen.
void problem(const char *what) {
    std::printf("PROBLEM: %s\n", what);
    fail();
}

bool has_graphics(const FakeNvgpu::Group &group) {
    return std::ranges::any_of(group.channels, &FakeNvgpu::Channel::depth_culling);
}

// Is it a channel of Vulkan in a graphics context? CUDA's channels in there have another address space.
bool is_of_vulkan(const FakeNvgpu::Channel &channel) {
    return !channel.of_culkan && channel.address_space == channel.group->graphics_in;
}

bool is_in_use(const FakeNvgpu::Group &group, uint32_t subcontext) {
    return std::ranges::any_of(group.channels,
                               [&](const auto *channel) { return channel->subcontext == subcontext; });
}

// The arguments of a call.
template <typename Args> Args &as(void *arguments) { return *static_cast<Args *>(arguments); }

// The word that has this address on the GPU, or null if it is not in this memory.
uint32_t *word_at(const FakeNvgpu::MemoryPointer &memory, uint64_t address) {
    const size_t word = address % kMostMemory / sizeof(uint32_t);
    return memory && word < memory->words.size() ? &memory->words[word] : nullptr;
}

} // namespace

thread_local const DriverCall *FakeNvgpu::ProgramCall::current = nullptr;
thread_local bool              FakeNvgpu::is_recorded_         = false;
thread_local bool              FakeNvgpu::by_culkan_           = false;

// ---- For tests ----

FakeNvgpu::Channel *FakeNvgpu::channel_of_culkan(const Group &group) {
    std::lock_guard lock(mutex_);
    const auto      found = std::ranges::find_if(group.channels, &Channel::of_culkan);
    return found == group.channels.end() ? nullptr : *found;
}

std::string FakeNvgpu::leftovers() {
    std::lock_guard lock(mutex_);
    std::string     all;
    for (const auto &[number, file] : files_) all += "file " + std::to_string(number) + ", ";
    for (const auto &[number, memory] : memory_) all += "memory " + std::to_string(number) + ", ";
    if (!mapped_.empty()) all += "mapped memory";
    return all;
}

void FakeNvgpu::set_busy(bool busy) {
    std::lock_guard lock(mutex_);
    busy_ = busy;
    if (busy) return;
    // The GPU can take the channels in any order. For Culkan, it is the hardest if its own come first.
    for (const bool of_culkan : {true, false})
        for (const auto &[number, file] : files_)
            if (const auto *channel = std::get_if<std::shared_ptr<Channel>>(&file);
                channel && (*channel)->of_culkan == of_culkan)
                run_commands(**channel);
}

int FakeNvgpu::open_control_file() {
    std::lock_guard lock(mutex_);
    return add_file(Device::Control);
}

int FakeNvgpu::allocate_memory(const std::vector<uint32_t> &words) {
    std::lock_guard lock(mutex_);
    return add_file(std::make_shared<Memory>(words, true));
}

int FakeNvgpu::count_calls_of_culkan(uint32_t request) {
    std::lock_guard lock(mutex_);
    return static_cast<int>(std::ranges::count(calls_of_culkan, request, &Call::request));
}

void FakeNvgpu::play_events(Driver &driver, const std::vector<RecordedEvent> &events) {
    is_playing_ = true;
    for (const RecordedEvent &event : events) {
        if (event.kind == RecordedEvent::Kind::File && event.path == kControlPath) {
            std::lock_guard lock(mutex_);
            files_[event.file] = Device::Control;
        }
        play(driver, played_.emplace_back(1, event));

        std::lock_guard lock(mutex_);
        if (event.kind == RecordedEvent::Kind::Close && files_.contains(event.file)) close_file(event.file);
        if (event.size > 0) files_.erase(mapped_file_); // The program closes it as well, but this is not recorded.
    }
    is_playing_ = false;
}

// ---- Files ----

int FakeNvgpu::add_file(File file) {
    int number = recorded_file_;
    if (number < 0) // As always, a new file gets the lowest number that is free.
        for (number = lowest_file; files_.contains(number);) number++;
    files_[number] = std::move(file);
    return number;
}

bool FakeNvgpu::has_device(const char *path) { return path == std::string(kControlPath); }

int FakeNvgpu::open_device(const char *path) {
    std::lock_guard lock(mutex_);
    if (path == missing_device) return refuse_with(EACCES);
    return add_file(path == std::string(kMemoryPath) ? Device::Nvmap : Device::Control);
}

void FakeNvgpu::close_device(int file) { close_file(file); }

int FakeNvgpu::duplicate(int file) {
    std::lock_guard lock(mutex_);
    return files_.contains(file) ? add_file(File(files_[file])) : refuse_with(EBADF);
}

size_t FakeNvgpu::size_of(int file) {
    if (is_playing_) return RecordedPlatform::size_of(file);
    const auto memory = find<Memory>(file);
    return memory ? memory->words.size() * sizeof(uint32_t) : 0;
}

void FakeNvgpu::close_file(int file, bool culkan_knows) {
    std::lock_guard lock(mutex_);
    if (!files_.contains(file)) return problem("a file is closed that is not open");
    const auto channel = find<Channel>(file);
    const auto group   = channel ? channel->group : find<Group>(file);
    if (group && culkan_knows && (!channel || is_of_vulkan(*channel))) vulkan_takes_apart(*group);
    if (group && channel) leave_group(*channel, true);
    files_.erase(file);
}

std::string FakeNvgpu::path_of(int file) {
    std::unique_lock lock(mutex_);
    if (files_.contains(file)) return "a file of NVIDIA's driver";
    lock.unlock();
    return RecordedPlatform::path_of(file); // A recorded program also uses files that do not matter here.
}

void *FakeNvgpu::map(int file, size_t size) {
    std::lock_guard lock(mutex_);
    const auto      memory = find<Memory>(file);
    if (cannot_map || !memory || memory->words.size() * sizeof(uint32_t) < size) return nullptr;
    mapped_[memory->words.data()] = memory;
    return memory->words.data();
}

void FakeNvgpu::unmap(void *address, size_t) {
    std::lock_guard lock(mutex_);
    if (mapped_.erase(address) == 0) problem("memory is unmapped that is not mapped");
}

void FakeNvgpu::set_environment(const char *name, const char *value) {
    std::lock_guard lock(mutex_);
    RecordedPlatform::set_environment(name, value);
}

// ---- Calls ----

int FakeNvgpu::driver_call(int file, unsigned long request, void *arguments) {
    std::lock_guard lock(mutex_);
    is_recorded_ = false;
    if (!is_playing_) return RecordedPlatform::driver_call(file, request, arguments);

    const auto          *bytes = static_cast<const uint8_t *>(arguments);
    const size_t         size  = arguments ? _IOC_SIZE(request) : 0;
    std::vector<uint8_t> copy(bytes, bytes + size);

    is_recorded_     = true;
    const int result = RecordedPlatform::driver_call(file, request, arguments);
    if (!is_recorded_) return result; // own_call() has answered it.
    if (files_.contains(file)) repeat(file, static_cast<uint32_t>(request), copy, arguments, result);
    return result;
}

// Does what the driver has done in a recorded call, as far as that matters here.
void FakeNvgpu::repeat(int file, uint32_t request, std::vector<uint8_t> &arguments, void *outcome, int result) {
    by_culkan_ = false;
    switch (request) {
    // The driver chooses the numbers of new files, and most addresses. These are taken from the recording.
    case kCreateAddressSpace: recorded_file_ = as<CreateAddressSpaceArgs>(outcome).file; break;
    case kCreateGroup: recorded_file_ = as<CreateGroupArgs>(outcome).file; break;
    case kCreateChannel: recorded_file_ = as<CreateChannelArgs>(outcome).file; break;
    case kReserveAddresses: {
        const auto &args = as<ReserveAddressesArgs>(outcome);
        find<AddressSpace>(file)->reserved[args.address] = args.pages * args.page_size;
        return;
    }
    case kMapOnGpu: {
        const auto &args     = as<MapOnGpuArgs>(outcome);
        mapped_file_         = args.memory;
        files_[mapped_file_] = find<AddressSpace>(file)->mapped[args.address] = std::make_shared<Memory>();
        return;
    }
    // These have only one possible outcome.
    case kReleaseAddresses:
    case kUnmapOnGpu:
    case kSetAddressSpace:
    case kCreateSubcontext:
    case kDeleteSubcontext:
    case kAddChannel:
    case kRemoveChannel:
    case kSetCacheWays:
    case kSetWatchdog:
    case kStartChannel:
    case kStartForVulkan:
    case kCreateObject:
    case kSetDepthCulling:
    case kSetInterruption: break;
    default: return;
    }
    CHECK_EQ(answer(file, request, arguments.data()), result);
    recorded_file_ = -1;
    if (request == kCreateSubcontext)
        CHECK_EQ(as<CreateSubcontextArgs>(arguments.data()).subcontext,
                 as<CreateSubcontextArgs>(outcome).subcontext);
}

int FakeNvgpu::own_call(int file, unsigned long request, void *arguments) {
    const DriverCall *program = ProgramCall::current;
    const auto        code    = static_cast<uint32_t>(request);
    is_recorded_              = false;
    by_culkan_                = !program || program->file != file || program->request != request ||
                 program->arguments != arguments;
    if (!by_culkan_) return answer(file, code, arguments);

    if (!files_.contains(file)) problem("Culkan uses a file that is not open");
    if (const auto other_thread = before.extract(code)) let_others_in(other_thread.mapped());
    by_culkan_                = true; // still, or again
    const auto   error_wanted = refused.find(code);
    const int    result       = error_wanted != refused.end() ? refuse_with(error_wanted->second)
                                                              : answer(file, code, arguments);
    const int    error        = errno;
    const auto  *bytes        = static_cast<const uint8_t *>(arguments);
    const size_t size         = arguments ? _IOC_SIZE(request) : 0;
    if (code == kDescribeGpu || code == kListTpcs) was_asked_about_gpu = true;
    else calls_of_culkan.push_back({file, code, {bytes, bytes + size}, result});
    if (const auto other_thread = after.extract(code)) let_others_in(other_thread.mapped());
    errno = error;
    return result;
}

int FakeNvgpu::answer(int file, uint32_t request, void *arguments) {
    if (!files_.contains(file)) return refuse_with(EBADF);
    if (!arguments && _IOC_SIZE(request) > 0) return refuse_with(EFAULT);
    const auto *device  = std::get_if<Device>(&files_[file]);
    const auto  space   = find<AddressSpace>(file);
    const auto  group   = find<Group>(file);
    const auto  channel = find<Channel>(file);
    const auto  kind    = _IOC_TYPE(request);
    if (kind == 'G' && device && *device == Device::Control) return answer_control(request, arguments);
    if (kind == 'N' && device && *device == Device::Nvmap) return answer_nvmap(request, arguments);
    if (kind == 'A' && space) return answer_address_space(space, request, arguments);
    if (kind == 'T' && group) return answer_group(group, request, arguments);
    if (kind == 'H' && channel) return answer_channel(*channel, request, arguments);
    return refuse_with(ENOTTY);
}

int FakeNvgpu::answer_control(uint32_t request, void *arguments) {
    if (request == kDescribeGpu) {
        const auto    &args = as<DescribeGpuArgs>(arguments);
        GpuDescription gpu{};
        gpu.architecture   = architecture;
        gpu.implementation = implementation;
        gpu.compute_type   = kComputeType;
        std::memcpy(reinterpret_cast<void *>(args.buffer), &gpu, std::min(sizeof gpu, args.size));
    } else if (request == kListTpcs) {
        const auto    &args   = as<ListTpcsArgs>(arguments);
        const uint32_t tpcs[] = {0xf, 0xf};
        const size_t   size   = std::min<size_t>(sizeof tpcs, args.size);
        std::memcpy(reinterpret_cast<void *>(args.buffer), tpcs, size);
    } else if (request == kCreateAddressSpace) {
        auto space          = std::make_shared<AddressSpace>();
        space->next_address = first_address;
        as<CreateAddressSpaceArgs>(arguments).file = add_file(space);
    } else if (request == kCreateGroup) {
        as<CreateGroupArgs>(arguments).file = add_file(std::make_shared<Group>());
    } else if (request == kCreateChannel) {
        auto &args         = as<CreateChannelArgs>(arguments);
        auto  channel      = std::make_shared<Channel>();
        channel->run_list  = args.run_list;
        channel->of_culkan = by_culkan_;
        args.file          = add_file(channel);
    }
    return 0;
}

int FakeNvgpu::answer_nvmap(uint32_t request, void *arguments) {
    if (request == kFreeMemory) {
        const auto number = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(arguments));
        return memory_.erase(number) > 0 ? 0 : refuse_with(EINVAL);
    }
    if (request == kCreateMemory) {
        auto &args           = as<MemoryArgs>(arguments);
        args.number          = ++memory_so_far_;
        memory_[args.number] = std::make_shared<Memory>(std::vector<uint32_t>(args.size / 4), false);
        return 0;
    }
    if (request == (nvmap_knows_nodes ? kAllocateMemoryOnNode : kAllocateMemory)) {
        const auto &args  = as<AllocateMemoryArgs>(arguments);
        const auto  found = memory_.find(args.number);
        if (found == memory_.end() || args.heaps != kOrdinaryMemory) return refuse_with(EINVAL);
        if (args.flags >> 16 == 0) problem("nvmap writes to the kernel log that this memory has no tag");
        found->second->allocated = true;
        return 0;
    }
    if (request == kExportMemory) {
        auto      &args  = as<MemoryArgs>(arguments);
        const auto found = memory_.find(args.number);
        if (found == memory_.end() || !found->second->allocated) return refuse_with(EINVAL);
        args.file = add_file(found->second);
        return 0;
    }
    if (nvmap_knows_nodes) problem("nvmap writes to the kernel log that it does not know a request");
    return refuse_with(ENOTTY);
}

int FakeNvgpu::answer_address_space(const std::shared_ptr<AddressSpace> &space, uint32_t request,
                                    void *arguments) {
    if (request == kSetAddressSpace) {
        const auto channel = find<Channel>(as<SetAddressSpaceArgs>(arguments).channel);
        if (!channel || channel->address_space) return refuse_with(EINVAL);
        channel->address_space = space;
    } else if (request == kReserveAddresses) {
        const auto    &args = as<ReserveAddressesArgs>(arguments);
        const uint64_t size = args.pages * args.page_size;
        for (const auto &[address, reserved] : space->reserved)
            if (args.address < address + reserved && address < args.address + size) return refuse_with(EINVAL);
        if (args.flags != kAtThisAddress || size == 0) return refuse_with(EINVAL);
        space->reserved[args.address] = size;
    } else if (request == kReleaseAddresses) {
        const auto    &args = as<ReleaseAddressesArgs>(arguments);
        const uint64_t size = args.pages * args.page_size;
        const auto     area = space->reserved.find(args.address);
        if (area == space->reserved.end() || area->second != size) return refuse_with(EINVAL);
        space->reserved.erase(area);
        space->mapped.erase(space->mapped.lower_bound(args.address),
                            space->mapped.lower_bound(args.address + size));
    } else if (request == kMapOnGpu) {
        return map(*space, as<MapOnGpuArgs>(arguments));
    } else if (request == kUnmapOnGpu) {
        if (space->mapped.erase(as<UnmapOnGpuArgs>(arguments).address) == 0) return refuse_with(EINVAL);
    }
    return 0;
}

int FakeNvgpu::map(AddressSpace &space, MapOnGpuArgs &args) {
    const auto memory = find<Memory>(args.memory);
    if (!memory) return refuse_with(EBADF);
    const uint64_t size = args.size ? args.size : memory->words.size() * sizeof(uint32_t);
    if (args.offset || size > kMostMemory || args.page_size != 4096 || args.compressed_kind != kNotCompressed)
        return refuse_with(EINVAL);
    if (args.flags & kAtThisAddress) {
        const auto area = space.reserved.find(args.address);
        if (area == space.reserved.end() || area->second < size || space.mapped.contains(args.address))
            return refuse_with(EINVAL);
    } else {
        args.address = space.next_address;
        space.next_address += kMostMemory;
    }
    space.mapped[args.address] = memory;
    return 0;
}

int FakeNvgpu::answer_group(const std::shared_ptr<Group> &group, uint32_t request, void *arguments) {
    switch (request) {
    case kCreateSubcontext: return create_subcontext(*group, as<CreateSubcontextArgs>(arguments));
    case kDeleteSubcontext: {
        const uint32_t subcontext = as<DeleteSubcontextArgs>(arguments).subcontext;
        if (is_in_use(*group, subcontext)) return refuse_with(EINVAL);
        group->subcontexts.erase(subcontext);
        return 0;
    }
    case kAddChannel: return add_channel(group, as<AddChannelArgs>(arguments));
    case kRemoveChannel: {
        const auto channel = find<Channel>(as<RemoveChannelArgs>(arguments));
        if (!channel || channel->group != group) return refuse_with(EINVAL);
        if (!channel->waiting.empty()) return refuse_with(EAGAIN);
        if (is_of_vulkan(*channel)) vulkan_takes_apart(*group);
        leave_group(*channel, false);
        channel->accepts_nothing = true;
        return 0;
    }
    case kSetCacheWays:
    case kGetCacheWays:
    case kSetCachePromotion:
        if (group->channels.empty()) problem("the driver crashes, because this group is empty");
        group->cache_calls++;
        return 0;
    default: return 0;
    }
}

int FakeNvgpu::create_subcontext(Group &group, CreateSubcontextArgs &args) {
    const auto space = find<AddressSpace>(args.address_space);
    if (!space) return refuse_with(EINVAL);
    uint32_t number = kGraphicsSubcontext;
    if (args.type == kAsyncSubcontext) {
        number = by_culkan_ ? first_subcontext_of_culkan : 1;
        while (number < kSubcontexts && group.subcontexts.contains(number)) number++;
        if (number == kSubcontexts) number = kGraphicsSubcontext; // This is what the driver does, too.
    }
    if (group.subcontexts.contains(number)) return refuse_with(ENOSPC);
    group.subcontexts[number] = space;
    args.subcontext           = number;
    return 0;
}

int FakeNvgpu::add_channel(const std::shared_ptr<Group> &group, const AddChannelArgs &args) {
    const auto channel = find<Channel>(args.channel);
    if (!channel || channel->group || channel->accepts_nothing) return refuse_with(EINVAL);
    if (args.subcontext == kGraphicsSubcontext) {
        group->subcontexts.try_emplace(args.subcontext, channel->address_space);
        group->graphics_in = channel->address_space;
    }
    const auto subcontext = group->subcontexts.find(args.subcontext);
    if (subcontext == group->subcontexts.end() || subcontext->second != channel->address_space)
        return refuse_with(EINVAL);
    if (group->run_list >= 0 && group->run_list != channel->run_list) return refuse_with(EINVAL);
    group->run_list = channel->run_list;
    group->channels.insert(channel.get());
    channel->group      = group;
    channel->subcontext = args.subcontext;
    return 0;
}

void FakeNvgpu::leave_group(Channel &channel, bool closed) {
    const bool                   was_of_vulkan = is_of_vulkan(channel);
    const std::shared_ptr<Group> group         = std::move(channel.group);
    channel.waiting.clear();
    group->channels.erase(&channel);
    const bool is_last_of_vulkan =
        was_of_vulkan && std::ranges::none_of(group->channels, [&](const Channel *other) {
            return other->address_space == channel.address_space;
        });
    if (is_last_of_vulkan && !group->channels.empty() && group->saves_depth_culling)
        problem("the GPU faults when it saves depth-culling data for CUDA, because Vulkan has left");
    if (closed && !is_in_use(*group, channel.subcontext)) group->subcontexts.erase(channel.subcontext);
}

// From now on, Culkan's own channel must not be in the group. It may only stay if the GPU hangs.
void FakeNvgpu::vulkan_takes_apart(const Group &group) {
    if (channel_of_culkan(group) && !hangs)
        problem("Vulkan takes the context apart while our channel is still in there");
}

int FakeNvgpu::answer_channel(Channel &channel, uint32_t request, void *arguments) {
    switch (request) {
    case kSetWatchdog:
        if (as<SetWatchdogArgs>(arguments).flags & kWatchdogOff) channel.watchdog = false;
        return 0;
    case kStartChannel: {
        const uint32_t entries = as<StartChannelArgs>(arguments).ring_entries;
        if (entries < 4 || (entries & (entries - 1))) return refuse_with(EINVAL);
        channel.started = true;
        return 0;
    }
    case kStartForVulkan: channel.started = true; return 0;
    case kCreateObject:
        if (!channel.group) return refuse_with(EINVAL);
        change_context(channel);
        return 0;
    case kSetDepthCulling:
        change_context(channel);
        // If the context has a buffer already, this one is ignored.
        if (!has_graphics(*channel.group))
            channel.group->saves_depth_culling = as<SetDepthCullingArgs>(arguments).mode != kDropDepthCulling;
        channel.depth_culling = true;
        return 0;
    case kSetInterruption:
        change_context(channel);
        if (as<SetInterruptionArgs>(arguments).compute == kAtAnyInstruction && has_graphics(*channel.group)) {
            if (!is_of_vulkan(channel)) problem("the driver writes errors to the kernel log because of CUDA");
            return refuse_with(EINVAL);
        }
        return 0;
    case kSubmit: return submit(channel, as<SubmitArgs>(arguments));
    default: return 0;
    }
}

// The driver changes the context that a channel is in. Our channel must not do anything meanwhile.
void FakeNvgpu::change_context(const Channel &channel) {
    Group &group = *channel.group;
    if (const Channel *ours = channel_of_culkan(group); ours && !ours->waiting.empty() && !hangs)
        problem("our commands are waiting while the driver changes the context");
    if (!slow || is_recorded_) return;

    group.changing = true;
    let_others_in([] { std::this_thread::sleep_for(std::chrono::microseconds(50)); });
    group.changing = false;
}

// ---- The GPU ----

int FakeNvgpu::submit(Channel &channel, const SubmitArgs &args) {
    if (channel.accepts_nothing) return refuse_with(ETIMEDOUT);
    if (!channel.started || !channel.address_space || !channel.group) return refuse_with(EINVAL);
    if (channel.ring_is_full) return refuse_with(EAGAIN);
    if (channel.of_culkan && channel.group->changing)
        problem("we give the GPU commands while the driver changes the context");
    if (by_culkan_ && !(args.flags & kDoNotKeepMemory))
        problem("Vulkan cannot unmap memory before the GPU has run our commands");
    for (uint32_t i = 0; i < args.count; i++) {
        const uint64_t entry = reinterpret_cast<const uint64_t *>(args.entries)[i];
        channel.waiting.push_back({entry & 0xffffffffff, entry >> 42});
    }
    if (!busy_) run_commands(channel);
    return 0;
}

void FakeNvgpu::run_commands(Channel &channel) {
    while (!channel.waiting.empty()) {
        const Job job = channel.waiting.front();
        channel.waiting.pop_front();
        const MemoryPointer memory = memory_at(*channel.address_space, job.address);
        const uint32_t     *first  = word_at(memory, job.address);
        if (!first) return problem("the GPU faults, because the commands are not in memory");
        run(channel, first, job.words);
    }
}

void FakeNvgpu::run_without_driver_call(int channel, const std::vector<uint32_t> &commands) {
    std::lock_guard lock(mutex_);
    run(*find<Channel>(channel), commands.data(), commands.size());
}

// The memory that a channel sees at this address, or null if there is none.
FakeNvgpu::MemoryPointer FakeNvgpu::memory_at(const AddressSpace &space, uint64_t address) {
    const auto mapped = space.mapped.find(address / kMostMemory * kMostMemory);
    return mapped == space.mapped.end() ? nullptr : mapped->second;
}

void FakeNvgpu::run(Channel &channel, const uint32_t *next, size_t words) {
    for (const uint32_t *end = next + words; next < end;) {
        const uint32_t header = *next++;
        const uint32_t method = (header & 0xfff) << 2;
        const uint32_t count  = header >> 16 & 0x1fff;
        if ((header >> 13 & 7) != 1) problem("a command for another subchannel");
        if (header >> 29 == 4) {
            run_command(channel, method, count); // The value is in the place of the count.
        } else if (header >> 29 == 1) {
            for (uint32_t i = 0; i < count; i++) run_command(channel, method + 4 * i, *next++);
        } else if (header >> 29 == 5) {
            for (uint32_t i = 0; i < count; i++) run_command(channel, method + (i ? 4 : 0), *next++);
        } else {
            return problem("the GPU does not understand a command");
        }
    }
}

void FakeNvgpu::run_command(Channel &channel, uint32_t method, uint32_t value) {
    Group &group = *channel.group;
    switch (method) {
    case 0x000: channel.selected_type = value; return;
    case 0x05c:
    case 0x060:
    case 0x064:
    case 0x068: channel.semaphore[(method - 0x05c) / 4] = value; return;
    case 0x06c: {
        const uint64_t address = channel.semaphore[0] | uint64_t{channel.semaphore[1]} << 32;
        uint32_t      *target  = word_at(memory_at(*channel.address_space, address), address);
        if (!target || value != kWriteWhenIdle) return problem("the GPU cannot write a semaphore");
        if (writes_semaphores)
            std::atomic_ref(*target).store(channel.semaphore[2], std::memory_order_release);
        return;
    }
    case 0x078: return; // Wait until the GPU is idle.
    default: break;
    }
    if (channel.selected_type != kComputeType) return problem("a command without a compute object");
    if (method >= kFirstMacro) {
        if (method % 8 == 0) channel.parameters.clear(); // This one starts a macro.
        channel.parameters.push_back(value);
        return use_macro_engine(channel);
    }
    switch (method) {
    case 0x148:
    case 0x14c: return; // the start and the end of commands that belong together
    case 0x1e8:
        group.mode = value;
        group.mode_changes++;
        return;
    case 0x1ec:
        if (value == 0) { // The engine drops its state from now on.
            group.switch_buffer = 0;
            return;
        }
        // The macro before that has got the address.
        if (channel.parameters.size() != 3) return problem("a switch buffer without an address");
        group.switch_buffer = uint64_t{channel.parameters[1]} << 32 | channel.parameters[2];
        return;
    case 0x270: group.quota = value; return;
    case 0x56c: return use_macro_engine(channel); // a memory barrier of the engine
    default: problem("the GPU does not know a command");
    }
}

// When the engine goes to another subcontext, it saves its state in the one that it leaves, and loads the state
// that belongs to the new one.
void FakeNvgpu::use_macro_engine(const Channel &channel) {
    Group     &group      = *channel.group;
    const auto has_buffer = [&](uint32_t subcontext) {
        const auto space = group.subcontexts.find(subcontext);
        return space != group.subcontexts.end() && memory_at(*space->second, group.switch_buffer);
    };
    const auto old = std::exchange(group.macro_engine_in, channel.subcontext);
    if (!group.switch_buffer || old == channel.subcontext) return;
    if (!has_buffer(channel.subcontext)) problem("the GPU faults, because the macro engine cannot load its state");

    if (old && !has_buffer(*old)) problem("the GPU faults, because the macro engine cannot save its state");
}

} // namespace test

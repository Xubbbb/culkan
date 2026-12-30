#include "fake_program.h"

#include "arch/commands.h"
#include "test.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>

using namespace culkan;
using namespace culkan::nvgpu;

namespace test {
namespace {

constexpr uint32_t kGraphicsType      = 0xc797;
constexpr uint32_t kComputeType       = 0xc7c0;
constexpr uint32_t kCopyType          = 0xc7b5;
constexpr uint32_t kSyncSubcontext    = 0;
constexpr uint32_t kStartForVulkan    = 0x4020487b; // NVGPU_IOCTL_CHANNEL_ALLOC_GPFIFO_EX
constexpr uint32_t kSetErrorNotifier  = 0xc018486f;
constexpr uint32_t kSetEvents         = 0xc0105407;
constexpr uint32_t kSetTimeSlice      = 0x40085409;
constexpr uint32_t kSaveDepthCulling  = 2; // NVGPU_ZCULL_MODE_SEPARATE_BUFFER

struct Unknown { // arguments that nobody looks at
    uint8_t bytes[64] = {};
};

template <typename Commands>
std::vector<uint32_t> operator+(std::vector<uint32_t> all, const Commands &more) {
    all.insert(all.end(), more.begin(), more.end());
    return all;
}

// Commands for the GPU.
const std::vector<uint32_t> kWaitForIdle   = {0x8000201e}; // It works without a compute object.
const std::vector<uint32_t> kSelectCompute = {0x20012000, kComputeType}; // SET_OBJECT on subchannel 1
const std::vector<uint32_t> kSelectIntraSm = kSelectCompute + mode_commands(CULKAN_INTRA_SM, kComputeType);
const std::vector<uint32_t> kSelectInterSm = kSelectCompute + mode_commands(CULKAN_INTER_SM, kComputeType);
const auto kResetQuota = quota_commands(FakeProgram::kQuotaOfVulkan, CULKAN_CAP_BESIDE_GRAPHICS);
const std::vector<uint32_t> kUseMacroEngine = {0x20012000, kComputeType, 0x2001215b, 0};

// This is how Vulkan's driver does it. A macro takes the address of the buffer.
std::vector<uint32_t> set_up_switch_buffer(uint64_t address) {
    const auto high = static_cast<uint32_t>(address >> 32), low = static_cast<uint32_t>(address);
    return kSelectCompute + std::vector<uint32_t>{0xa0032ec8, 0, high, low, 0x2001207b, 0x79781};
}

// Vulkan's memory is of this kind. The GPU reads it through its cache.
constexpr uint32_t kThroughCache = 1u << 2;
constexpr int16_t  kGeneric      = 6;

} // namespace

// ---- Calls ----

int FakeProgram::try_call(int file, uint32_t request, void *arguments) {
    const DriverCall             call{Caller::Other, file, request, arguments};
    const FakeNvgpu::ProgramCall marked(call);
    return driver_.on_call(call) == 0 ? 0 : errno;
}

void FakeProgram::check(int error, int file, uint32_t request) {
    if (!error) return;
    std::printf("the program's request %x to file %d fails with error %d\n", request, file, error);
    fail();
}

void FakeProgram::remove_channel(int group, int channel) {
    call(group, kRemoveChannel, RemoveChannelArgs{channel});
}

void FakeProgram::close(int file) {
    driver_.on_close(file);
    nvgpu_.close_file(file);
}

int FakeProgram::open_control_file() {
    const int       control = nvgpu_.open_control_file();
    GpuDescription  gpu{};
    DescribeGpuArgs args{sizeof gpu, reinterpret_cast<uintptr_t>(&gpu)};
    call(control, kDescribeGpu, args);
    return control;
}

int FakeProgram::create_address_space(int control) {
    return call(control, kCreateAddressSpace, CreateAddressSpaceArgs{}).file;
}

int FakeProgram::create_group(int control) {
    return call(control, kCreateGroup, CreateGroupArgs{}).file;
}

int FakeProgram::create_channel(int control, int address_space, int run_list) {
    const int channel = call(control, kCreateChannel, CreateChannelArgs{.run_list = run_list}).file;
    call(address_space, kSetAddressSpace, SetAddressSpaceArgs{channel});
    return channel;
}

uint32_t FakeProgram::create_subcontext(int group, int address_space, uint32_t type) {
    return call(group, kCreateSubcontext, CreateSubcontextArgs{type, address_space, 0, 0}).subcontext;
}

void FakeProgram::submit(int channel, uint64_t address, size_t words) {
    const uint64_t entry = address | uint64_t{words} << 42;
    call(channel, kSubmit, SubmitArgs{reinterpret_cast<uintptr_t>(&entry), words ? 1u : 0u, 0, {}});
}

void FakeProgram::submit_something(int channel, int address_space) {
    const int memory = nvgpu_.allocate_memory(kWaitForIdle);
    submit(channel, map_on_gpu(address_space, memory), kWaitForIdle.size());
    nvgpu_.close_file(memory);
}

uint64_t FakeProgram::map_on_gpu(int address_space, int memory) {
    const MapOnGpuArgs args{kThroughCache, kNotCompressed, kGeneric, memory, 4096, 0, 0, 0};
    return call(address_space, kMapOnGpu, args).address;
}

uint64_t FakeProgram::allocate_on_gpu(int address_space, size_t size) {
    const int      memory  = nvgpu_.allocate_memory(std::vector<uint32_t>(size / sizeof(uint32_t)));
    const uint64_t address = map_on_gpu(address_space, memory);
    nvgpu_.close_file(memory);
    return address;
}

// ---- Vulkan ----

std::vector<int> FakeProgram::Vulkan::files() const {
    std::vector<int> all = graphics;
    all.insert(all.end(), async_compute.begin(), async_compute.end());
    all.insert(all.end(), others.begin(), others.end());
    all.insert(all.end(), small_groups.begin(), small_groups.end());
    all.insert(all.end(), {group, address_space, control});
    return all;
}

int FakeProgram::create_graphics_channel(Vulkan &vulkan, int group) {
    const int channel = create_channel(vulkan.control, vulkan.address_space, 0);
    call(group, kAddChannel, AddChannelArgs{channel, kGraphicsSubcontext, {}});
    call(channel, kStartForVulkan, Unknown{});
    call(channel, kCreateObject, CreateObjectArgs{kGraphicsType, 0, 0});
    call(channel, kSetErrorNotifier, Unknown{});
    const SetDepthCullingArgs depth_culling{vulkan.address, kSaveDepthCulling, 0};
    CHECK_EQ(call(channel, kSetDepthCulling, depth_culling).mode, kSaveDepthCulling);
    call(channel, kSetInterruption, SetInterruptionArgs{2, 1});
    submit(vulkan, channel, kWaitForIdle);
    select_mode_at_creation(vulkan, channel);
    return channel;
}

void FakeProgram::select_mode_at_creation(Vulkan &vulkan, int channel) {
    if (vulkan.stays_inter_sm)
        submit(vulkan, channel, kSelectInterSm);
    else if (selects_mode == SelectsMode::AtCreation)
        submit(vulkan, channel, kSelectIntraSm);
}

FakeProgram::Vulkan FakeProgram::create_vulkan_device(size_t queues) {
    const auto is_switched_off = [&](const char *variable) {
        const auto found = nvgpu_.environment.find(variable);
        return found != nvgpu_.environment.end() && found->second == "0";
    };
    Vulkan vulkan;
    vulkan.stays_inter_sm = is_switched_off("__GL_B9397F2F");
    vulkan.control        = open_control_file();
    vulkan.address_space  = create_address_space(vulkan.control);

    const int memory = nvgpu_.allocate_memory(std::vector<uint32_t>(4096));
    vulkan.commands  = nvgpu_.memory(memory);
    vulkan.address   = map_on_gpu(vulkan.address_space, memory);
    nvgpu_.close_file(memory);

    // Small groups with one graphics channel each come first. After the first one, the driver allocates some
    // memory that is as large as a switch buffer.
    for (int i = 0; i < 2; i++) {
        const int group = create_group(vulkan.control);
        vulkan.small_groups.push_back(group);
        create_subcontext(group, vulkan.address_space, kSyncSubcontext);
        vulkan.others.push_back(create_graphics_channel(vulkan, group));
        if (i == 0) allocate_on_gpu(vulkan.address_space, 0x3000);
    }

    if (has_async_compute) vulkan.switch_buffer = allocate_on_gpu(vulkan.address_space, 0x3000);
    allocate_on_gpu(vulkan.address_space, 0x1000);
    vulkan.group = create_group(vulkan.control);
    create_subcontext(vulkan.group, vulkan.address_space, kSyncSubcontext);
    for (size_t i = 0; i < queues; i++) {
        vulkan.graphics.push_back(create_graphics_channel(vulkan, vulkan.group));

        const auto subcontext = create_subcontext(vulkan.group, vulkan.address_space, kAsyncSubcontext);
        const int  channel    = create_channel(vulkan.control, vulkan.address_space, 0);
        vulkan.async_compute.push_back(channel);
        call(vulkan.group, kAddChannel, AddChannelArgs{channel, subcontext, {}});
        call(channel, kStartForVulkan, Unknown{});
        call(channel, kCreateObject, CreateObjectArgs{kComputeType, 0, 0});
        call(channel, kSetErrorNotifier, Unknown{});

        submit(vulkan, channel, kSelectCompute + kResetQuota);
        if (vulkan.switch_buffer) submit(vulkan, channel, set_up_switch_buffer(vulkan.switch_buffer));
        select_mode_at_creation(vulkan, channel);
    }

    // A channel for copies, in a group of its own.
    vulkan.small_groups.push_back(create_group(vulkan.control));
    vulkan.others.push_back(create_channel(vulkan.control, vulkan.address_space, 1));
    call(vulkan.small_groups.back(), kAddChannel, AddChannelArgs{vulkan.others.back(), 0, {}});
    call(vulkan.others.back(), kStartForVulkan, Unknown{});
    call(vulkan.others.back(), kCreateObject, CreateObjectArgs{kCopyType, 0, 0});
    return vulkan;
}

void FakeProgram::use(Vulkan &vulkan, int channel) {
    const bool first_time = vulkan.used.insert(channel).second;
    if (first_time && !vulkan.stays_inter_sm && selects_mode == SelectsMode::AtFirstUse)
        submit(vulkan, channel, kSelectIntraSm);
    const bool is_async_compute = std::ranges::count(vulkan.async_compute, channel) > 0;
    submit(vulkan, channel, is_async_compute ? kWaitForIdle + kUseMacroEngine : kWaitForIdle);
}

void FakeProgram::submit(Vulkan &vulkan, int channel, const std::vector<uint32_t> &commands) {
    if (vulkan.next_command + commands.size() > vulkan.commands->words.size()) vulkan.next_command = 0;
    std::ranges::copy(commands, &vulkan.commands->words[vulkan.next_command]);
    submit(channel, vulkan.address + 4 * vulkan.next_command, commands.size());
    vulkan.next_command += commands.size();
}

void FakeProgram::destroy(const Vulkan &vulkan) {
    const auto end = [&](int group, int channel) {
        submit_nothing(channel);
        remove_channel(group, channel);
        close(channel);
    };
    for (size_t i = 0; i < vulkan.small_groups.size(); i++) {
        end(vulkan.small_groups[i], vulkan.others[i]);
        close(vulkan.small_groups[i]);
    }
    for (const int channel : vulkan.graphics) end(vulkan.group, channel);
    call(vulkan.group, kDeleteSubcontext, DeleteSubcontextArgs{kGraphicsSubcontext, 0});
    for (const int channel : vulkan.async_compute) {
        const uint32_t subcontext = nvgpu_.channel(channel)->subcontext;
        end(vulkan.group, channel);
        call(vulkan.group, kDeleteSubcontext, DeleteSubcontextArgs{subcontext, 0});
    }
    close(vulkan.group);
    close(vulkan.address_space);
    close(vulkan.control);
}

// ---- CUDA ----

std::vector<int> FakeProgram::Cuda::files() const {
    std::vector<int> all = channels;
    all.insert(all.end(), copy_channels.begin(), copy_channels.end());
    all.insert(all.end(), copy_groups.begin(), copy_groups.end());
    all.insert(all.end(), {group, address_space, control});
    return all;
}

FakeProgram::Cuda FakeProgram::create_cuda_context() {
    Cuda cuda = start_cuda();
    for (int i = 0; i < 8; i++) add_cuda_channel(cuda);
    finish_cuda(cuda);
    return cuda;
}

FakeProgram::Cuda FakeProgram::start_cuda() {
    Cuda cuda;
    cuda.control       = open_control_file();
    cuda.address_space = create_address_space(cuda.control);
    start_group(cuda);
    return cuda;
}

void FakeProgram::start_group(Cuda &cuda) {
    cuda.group = create_group(cuda.control);
    create_subcontext(cuda.group, cuda.address_space, kAsyncSubcontext);
}

FakeProgram::Cuda FakeProgram::replace_cuda_context(const Cuda &old) {
    for (const int channel : old.channels) remove_channel(old.group, channel);
    for (const int file : old.files())
        if (file != old.control && file != old.address_space) close(file);
    Cuda cuda;
    cuda.control       = old.control;
    cuda.address_space = old.address_space;
    start_group(cuda);
    for (int i = 0; i < 8; i++) add_cuda_channel(cuda);
    finish_cuda(cuda);
    return cuda;
}

int FakeProgram::add_cuda_channel(Cuda &cuda) {
    const int channel = create_channel(cuda.control, cuda.address_space, 0);
    cuda.channels.push_back(channel);
    call(cuda.group, kAddChannel, AddChannelArgs{channel, 1, {}}); // the only subcontext that CUDA has
    call(channel, kSetWatchdog, SetWatchdogArgs{kWatchdogOff, 0});
    call(channel, kStartChannel, StartChannelArgs{1024, {}});
    call(channel, kCreateObject, CreateObjectArgs{kComputeType, 0, 0});
    call(channel, kSetErrorNotifier, Unknown{});
    if (cuda_uses_macro_engine) nvgpu_.run_without_driver_call(channel, kUseMacroEngine);
    return channel;
}

void FakeProgram::finish_cuda(Cuda &cuda) {
    for (const int run_list : {1, 3}) {
        cuda.copy_groups.push_back(create_group(cuda.control));
        for (int i = 0; i < 4; i++) {
            const int channel = create_channel(cuda.control, cuda.address_space, run_list);
            cuda.copy_channels.push_back(channel);
            call(cuda.copy_groups.back(), kAddChannel, AddChannelArgs{channel, 0, {}});
            call(channel, kStartChannel, StartChannelArgs{1024, {}});
            call(channel, kCreateObject, CreateObjectArgs{kCopyType, 0, 0});
        }
    }
    for (int i = 0; i < 4; i++) call(cuda.group, kSetEvents, Unknown{});
    call(cuda.channels.front(), kSetInterruption, SetInterruptionArgs{0, 4}); // at any instruction
    call(cuda.group, kSetTimeSlice, Unknown{});
    call(cuda.group, kSetCacheWays, CacheArgs{8, 0});
}

void FakeProgram::clear_memory(const Cuda &cuda) {
    nvgpu_.run_without_driver_call(cuda.channels.front(), kUseMacroEngine);
}

void FakeProgram::destroy(const Cuda &cuda) {
    for (const int file : cuda.files()) close(file);
}

} // namespace test

#include "simulated_gpu.h"

#include "arch/chip.h"
#include "culkan-admin/nvgpu.h"
#include "culkan-admin/rm.h"
#include "test.h"

#include <cerrno>
#include <cstring>
#include <iterator>
#include <sys/ioctl.h>
#include <utility>

namespace test {
namespace {

using namespace culkan::admin;

constexpr int kControlFile  = 100; // Both drivers have one for all GPUs,
constexpr int kDeviceFile   = 101; // and these belong to the one GPU that there is.
constexpr int kProfilerFile = 102;

constexpr uint32_t kInvalidArgument = 0x1f;

// A part of the RTX 4090's list of engines (NV_PTOP_DEVICE_INFO2), but in another order. These are a copy engine
// with its runlist at 0x00c00400, a gap, the GSP without a runlist, and the graphics engine.
constexpr uint32_t kEngines[] = {0x93020011, 0xc0104005, 0x00c00400, 0,          0x94000002,
                                 0x00110000, 0x80000040, 0xc040000c, 0x00c00000};

// One of the registers that together hold a set.
uint32_t word(const TpcSet &set, uint32_t index) {
    return static_cast<uint32_t>((set >> 32 * index & TpcSet(UINT32_MAX)).to_ulong());
}

int refuse_with(int error) {
    errno = error;
    return -1;
}

} // namespace

TpcSet tpcs(std::initializer_list<uint32_t> registers) {
    TpcSet set;
    size_t shift = 0;
    for (const uint32_t value : registers) {
        set |= TpcSet(value) << shift;
        shift += 32;
    }
    return set;
}

TpcSet rtx4090_split(unsigned quota) {
    static const std::map<unsigned, TpcSet> splits = {
        {1, tpcs({0x00001000})},
        {9, tpcs({0x41041000, 0x10410410})},
        {10, tpcs({0x41041002, 0x10410410})},
        {20, tpcs({0xc30c3082, 0x30c30c30})},
        {22, tpcs({0xc30c3186, 0x30c30c30})},
        {31, tpcs({0xc71c7186, 0x71c71c71})},
        {42, tpcs({0xcf3cf1c7, 0xf3cf3cf3})},
        {43, tpcs({0xcf3cf1cf, 0xf3cf3cf3})},
        {53, tpcs({0xdf7df3cf, 0xf7df7df7, 0x00000001})},
    };
    return splits.at(quota);
}

TpcSet orin_split(unsigned quota) {
    static const std::map<unsigned, TpcSet> splits = {
        {1, tpcs({0x80})}, {2, tpcs({0x88})}, {3, tpcs({0xc8})},
        {4, tpcs({0xcc})}, {5, tpcs({0xec})}, {6, tpcs({0xee})},
    };
    return splits.at(quota);
}

// ---- Every GPU ----

void SimulatedGpu::run_both_at(unsigned new_quota) {
    compute = split_at_(new_quota);
    mode    = 0;
    quota   = new_quota | 1 << 12 | 1 << 24; // The register also has a lower limit, and a switch.
}

bool SimulatedGpu::lock(int file) {
    CHECK(file == kDeviceFile || file == kProfilerFile); // The tool can work with other GPUs at the same time.
    return !is_taken;
}

std::string SimulatedGpu::read(const std::string &path) {
    if (!may_look_into_programs) {
        errno = EACCES;
        return "";
    }
    std::string text = "7f00-7f01 r-xp 00000000 08:01 42   /usr/lib/libc.so.6\n";
    for (const int process : programs)
        if (path == "/proc/" + std::to_string(process) + "/maps")
            text += "7f02-7f03 r-xp 00000000 08:01 43   /usr/lib/libculkan.so.0\n";
    return text;
}

uint32_t SimulatedGpu::read_register(uint32_t address) {
    const uint32_t index = address % 32 / 4;
    switch (address / 32 * 32) {
    case 0x0040a200: return word(working, index);
    case kSkippedTpcs: return word(skipped, index);
    case 0x0040a240: { // the TPCs that belong to compute work
        if (next_context || (cuda_is_last && have_finished_)) return word(working, index);
        return word(has_kernels() ? compute | kept_off : kept_off, index); // The GPU counts both.
    }
    }
    if (address == 0x0040a264) return mode;
    if (address == 0x00405b38) return quota;
    if (address == 0x00400380) return has_kernels() ? activity : 0;

    CHECK(architecture >= culkan::kAmpere); // Older GPUs do not have the rest.
    if (address == 0x000224fc) return std::size(kEngines) << 20; // NV_PTOP_DEVICE_INFO_CFG
    if (address - 0x00022800 < sizeof kEngines) return kEngines[(address - 0x00022800) / 4];
    CHECK_EQ(address, 0x00c00200u); // NV_RUNLIST_ENGINE_STATUS0
    if (next_context) return 1u << 31 | *next_context << 16 | 7 << 13 | context;
    return 1u << 31 | 1 << 13 | context;
}

void SimulatedGpu::write_register(uint32_t address, uint32_t value, uint32_t changed_bits) {
    if (address / 32 * 32 == kSkippedTpcs) {
        CHECK_EQ(changed_bits, UINT32_MAX);
        write_skipped(address % 32 / 4, value);
    } else if (address == 0x00405b38) { // the quota
        CHECK(host_is_stopped && !next_context);
        CHECK_EQ(changed_bits, 0x1ffu);
        quota = (quota & ~changed_bits) | value;
        if (compute.any()) compute = split_at_(value);
    } else {
        CHECK_EQ(address, 0x00c00094u); // NV_RUNLIST_SCHED_DISABLE
        CHECK(architecture >= culkan::kAmpere);
        if (value == 0) return let_host_go_on();
        if (host_is_stopped) return;
        host_is_stopped = true;
        calls_left_     = work;
    }
}

void SimulatedGpu::write_skipped(uint32_t index, uint32_t value) {
    if (architecture >= culkan::kAmpere && !programs.empty()) CHECK(host_is_stopped && programs.size() == 1);
    if (!read_only) {
        skipped &= ~(TpcSet(UINT32_MAX) << 32 * index);
        skipped |= TpcSet(value) << 32 * index;
    }
    if (index < (gpcs * bits_per_gpc - 1) / 32) return; // The set is not complete yet.
    written.push_back(skipped);
    for (uint32_t gpc = 0; gpc < gpcs; gpc++) {
        const TpcSet tpcs_of_gpc = working >> gpc * bits_per_gpc & TpcSet((1u << bits_per_gpc) - 1);
        CHECK((tpcs_of_gpc & ~(skipped >> gpc * bits_per_gpc)).any()); // Graphics needs one, or the GPU hangs.
    }
}

// Now the engine follows the register. But it only gives TPCs back to graphics if kernels have used exactly those that
// graphics had to stay off.
void SimulatedGpu::finish_kernels() {
    if (!has_kernels()) return;
    have_finished_        = true;
    const TpcSet taken    = compute & skipped;
    const TpcSet returned = compute == kept_off ? kept_off & ~skipped : TpcSet();
    if (cuda_is_last) kept_off = skipped; // at the next draw
    else kept_off = (kept_off & ~(returned & ~does_not_follow)) | (taken & ~does_not_follow);
}

void SimulatedGpu::switch_to(uint32_t other) {
    CHECK(!would_hang());
    others_[context] = {compute, kept_off, quota};
    compute          = others_[other].compute;
    kept_off         = others_[other].kept_off;
    quota            = others_[other].quota;
    context          = other;
    others_.erase(other);
    next_context.reset();
    turn_start_    = now_;
    have_finished_ = false; // They go on.
    calls_left_    = host_is_stopped ? work : 0;
}

void SimulatedGpu::take_turns_with(uint32_t other, std::chrono::microseconds length) {
    next_turn_   = other;
    turn_length_ = length;
    turn_start_  = now_;
}

void SimulatedGpu::pass(std::chrono::nanoseconds time) {
    now_ += time;
    if (host_is_stopped || !next_turn_ || time_of_turn() < turn_length_) return;
    switch_to(std::exchange(*next_turn_, context));
}

void SimulatedGpu::let_host_go_on() {
    host_is_stopped = false;
    have_finished_  = false; // There are new ones at once.
    calls_left_     = 0;
    CHECK(!would_hang()); // It can leave at any time now.
}

bool skip(const Gpu &gpu, const TpcSet &tpcs) { return gpu.skip_graphics(tpcs, gpu.sample().context); }

// ---- The driver for desktop and server GPUs ----

bool SimulatedRtx4090::has(const char *path) { return std::strcmp(path, device_file()) == 0; }

int SimulatedRtx4090::open(const char *path) {
    opened.push_back(path);
    if (std::strcmp(path, "/dev/nvidiactl") == 0) return kControlFile;
    if (std::strcmp(path, device_file()) == 0) return kDeviceFile;
    return refuse_with(ENOENT);
}

bool SimulatedRtx4090::write(const char *, const char *) {
    fail(); // Nothing has to be changed there.
    return false;
}

int SimulatedRtx4090::call(int file, unsigned long request, void *arguments) {
    CHECK_EQ(file, kControlFile);
    CHECK_EQ(_IOC_TYPE(request), static_cast<unsigned>('F'));
    if (broken) return refuse_with(EIO);
    switch (_IOC_NR(request)) {
    case rm::ListCardsArgs::kNumber: {
        CHECK_EQ(_IOC_SIZE(request), sizeof(rm::ListCardsArgs));
        auto &cards = static_cast<rm::ListCardsArgs *>(arguments)->cards;
        if (in_container) cards[1].valid = 1; // at 0000:00:00.0, with the number 0
        auto &card   = cards[3]; // The driver can leave gaps.
        card.valid   = 1;
        card.pci_bus = 1;
        card.id      = 0x100;
        card.minor   = in_container ? 1 : 0;
        return 0;
    }
    case rm::CreateArgs::kNumber: {
        CHECK_EQ(_IOC_SIZE(request), sizeof(rm::CreateArgs));
        auto &args = *static_cast<rm::CreateArgs *>(arguments);
        // The client is the first object. A device has to be below it, and a subdevice below the device.
        CHECK_EQ(args.client, objects_.empty() ? 0u : 1u);
        CHECK_EQ(args.parent, static_cast<uint32_t>(objects_.size()));
        objects_.push_back(args.type);
        args.object = static_cast<uint32_t>(objects_.size());
        if (args.type == rm::kDevice)
            CHECK_EQ(static_cast<rm::DeviceParameters *>(args.parameters)->gpu, 5u);
        if (args.type == rm::kSubdevice)
            CHECK_EQ(static_cast<rm::SubdeviceParameters *>(args.parameters)->number, 2u);
        return 0;
    }
    case rm::ControlArgs::kNumber: {
        CHECK_EQ(_IOC_SIZE(request), sizeof(rm::ControlArgs));
        auto &args = *static_cast<rm::ControlArgs *>(arguments);
        CHECK_EQ(args.client, 1u);
        args.status = control(objects_.at(args.object - 1), args.command, args.parameters,
                              args.parameters_size);
        return 0;
    }
    default: return refuse_with(EINVAL);
    }
}

uint32_t SimulatedRtx4090::control(uint32_t type, uint32_t command, void *parameters, uint32_t size) {
    if (command == rm::kGetGpuNumber && type == 0 && size == sizeof(rm::GpuNumberParameters)) {
        auto &gpu = *static_cast<rm::GpuNumberParameters *>(parameters);
        CHECK_EQ(gpu.id, 0x100u);
        CHECK_EQ(opened.back(), device_file()); // Before that, the driver does not know the GPU.
        gpu.gpu       = 5;
        gpu.subdevice = 2;
        return 0;
    }
    if (type != rm::kSubdevice) return kInvalidArgument;
    if (command == rm::kGetChip && size == sizeof(rm::ChipParameters)) {
        auto &chip          = *static_cast<rm::ChipParameters *>(parameters);
        chip.architecture   = architecture;
        chip.implementation = implementation;
        return 0;
    }
    if (command == rm::kDescribeEngine && size == sizeof(rm::EngineParameters)) {
        auto &engine = *static_cast<rm::EngineParameters *>(parameters);
        for (uint32_t i = 0; i < engine.count; i++) {
            if (engine.numbers[i].which == 0x07) engine.numbers[i].value = gpcs;
            if (engine.numbers[i].which == 0x17) engine.numbers[i].value = bits_per_gpc;
        }
        return 0;
    }
    if (command == rm::kGetProcesses && size == sizeof(rm::ProcessesParameters)) {
        auto &found = *static_cast<rm::ProcessesParameters *>(parameters);
        CHECK_EQ(found.kind, 0u);
        if (found.type != graphics_type) return 0;
        for (const int process : programs) found.processes[found.count++] = static_cast<uint32_t>(process);
        found.processes[found.count++] = kDesktop;
        return 0;
    }
    if (command == rm::kAccessRegisters && size == sizeof(rm::RegisterParameters)) {
        if (register_status != 0) return register_status;
        const auto &registers = *static_cast<rm::RegisterParameters *>(parameters);
        access(registers.accesses, registers.count);
        return 0;
    }
    return kInvalidArgument;
}

// ---- nvgpu ----

// A Jetson has the files of both drivers.
bool SimulatedOrin::has(const char *path) { return std::strncmp(path, "/dev/nv", 7) == 0; }

int SimulatedOrin::open(const char *path) {
    opened.push_back(path);
    if (std::strcmp(path, "/dev/nvgpu/igpu0/ctrl") == 0) return kControlFile;
    if (std::strcmp(path, "/dev/nvgpu/igpu0/prof") == 0) return kProfilerFile;
    fail(); // The files of the other driver are for the display.
    return refuse_with(ENOENT);
}

std::string SimulatedOrin::read(const std::string &path) {
    if (path != "/sys/kernel/debug/nvmap/iovmm/clients") return SimulatedGpu::read(path);
    if (!has_debug_files) return "";
    std::string text = "CLIENT              PROCESS      PID        SIZE\n";
    text += "user            gnome-shell " + std::to_string(kDesktop) + " 29740K\n";
    for (const int process : programs) text += "user  my game " + std::to_string(process) + " 121024K\n";
    return text + "total 150764K\n";
}

bool SimulatedOrin::write(const char *path, const char *text) {
    CHECK_EQ(std::string(path), "/sys/devices/platform/gpu.0/allow_all");
    if (settings_are_locked) return false;
    allows_all_registers = std::strcmp(text, "0") != 0;
    return true;
}

int SimulatedOrin::call(int file, unsigned long request, void *arguments) {
    if (broken) return refuse_with(EIO);
    if (file == kControlFile && request == nvgpu::kDescribeGpu) {
        const auto            &args = *static_cast<nvgpu::DescribeGpuArgs *>(arguments);
        nvgpu::GpuDescription &gpu  = *reinterpret_cast<nvgpu::GpuDescription *>(args.buffer);
        CHECK_EQ(args.size, sizeof gpu);
        gpu.architecture   = architecture;
        gpu.implementation = implementation;
        gpu.gpcs           = gpcs;
        gpu.tpcs_per_gpc   = bits_per_gpc;
        return 0;
    }
    CHECK_EQ(file, kProfilerFile);
    if (request == nvgpu::kSetPowerSaving) {
        saves_power = static_cast<nvgpu::SetPowerSavingArgs *>(arguments)->mode != 2; // ..._POWERGATE_MODE_DISABLE
        return 0;
    }
    if (request == nvgpu::kAccessRegisters) {
        CHECK(!saves_power);
        if (!allows_all_registers) return refuse_with(EINVAL);
        const auto &args     = *static_cast<nvgpu::AccessRegistersArgs *>(arguments);
        CHECK(args.count <= 1024); // NVGPU_IOCTL_DBG_REG_OPS_LIMIT
        auto       *accesses = reinterpret_cast<nvgpu::AccessRegistersArgs::Access *>(args.accesses);
        for (uint32_t i = 0; i < args.count; i++)
            if (accesses[i].address == refused_register) return refuse_with(EINVAL); // before it does anything
        access(accesses, args.count);
        return 0;
    }
    return refuse_with(ENOTTY);
}

} // namespace test

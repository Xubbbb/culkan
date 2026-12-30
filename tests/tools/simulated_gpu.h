// GPUs with their kernel drivers, as far as culkan-admin can see them.
#pragma once

#include "culkan-admin/gpu.h"
#include "test.h"

#include <algorithm>
#include <chrono>
#include <functional>
#include <initializer_list>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace test {

using culkan::admin::TpcSet;

// Builds a set from the registers that hold it, the first one first.
TpcSet tpcs(std::initializer_list<uint32_t> registers);

// An RTX 4090 has 64 working TPCs in 11 GPCs. Its registers have 6 bits for each GPC, but the first two GPCs
// have only 5 TPCs.
const TpcSet kRtx4090 = tpcs({0xfffff7df, 0xffffffff, 0x00000003});

// A Jetson AGX Orin has 8 TPCs in 2 GPCs, and 4 bits for each of these.
const TpcSet kOrin = tpcs({0xff});

// Which of them compute work gets at a quota, as measured on these boards. (On the RTX 4090, only for some
// quotas.)
TpcSet rtx4090_split(unsigned quota);
TpcSet orin_split(unsigned quota);

// The time limit of tests in which something else should end the tool long before. So they fail instead of
// hanging.
constexpr std::chrono::seconds kTooLong(10);

// What is the same for all GPUs. The classes below add the kernel drivers.
class SimulatedGpu : public culkan::admin::System {
public:
    // ---- What happens on the GPU. A test can change this at any time. ----

    // The context that is on the graphics engine
    uint32_t context = 7;
    TpcSet   compute;     // where its kernels run, if it has any. There are always more of them while Host runs.
    TpcSet   kept_off;    // the TPCs that graphics really stays off
    uint32_t quota = 256; // The register has this value before any context has run.
    uint32_t mode  = 0;

    TpcSet skipped; // those that graphics has to stay off, for all contexts

    // Lets kernels and graphics run at the same time in this context.
    void run_both_at(unsigned new_quota);

    TpcSet split(unsigned any_quota) const { return split_at_(any_quota); } // what kernels get

    unsigned gpu_quota() const { return quota & 0x1ff; }

    bool     kernels_pause   = false; // Then there are none at the moment.
    uint32_t activity        = 3 << 15 | 3 << 18; // NV_PGRAPH_ACTIVITY0 while there are some: the state of CWD and SKED
    bool     host_is_stopped = false; // Then the engine gets nothing new.
    int      work            = 3;     // after how many calls the kernels have finished then
    bool     cuda_is_last    = false; // All TPCs count as compute TPCs if there is no graphics work any more then.
    TpcSet   does_not_follow;         // where the engine ignores a change this time

    // The engine is just changing to this context. As long as it does, all TPCs count as compute TPCs.
    std::optional<uint32_t> next_context;

    // Another context gets on the engine. It has its own kernels and quota, or none if it is new.
    void switch_to(uint32_t other);

    // From now on, the context takes turns with this one while Host runs.
    void take_turns_with(uint32_t other, std::chrono::microseconds length);

    std::chrono::nanoseconds time_of_turn() const { return now_ - turn_start_; }

    // The same as `kept_off`, for a context that may be waiting for its next turn
    TpcSet kept_off_in(uint32_t any) const { return any == context ? kept_off : others_.at(any).kept_off; }

    // The tool does this. The driver for desktop GPUs does it too, when another program creates or destroys a context.
    void let_host_go_on();

    // Runs before every access to the registers.
    std::function<void()> next = [] {};

    // Runs after that, but only if this access changes `skipped`.
    std::function<void()> next_change = [] {};

    // ---- The GPU and the driver ----

    TpcSet   working;
    uint32_t bits_per_gpc;
    uint32_t gpcs;
    uint32_t architecture;
    uint32_t implementation;
    bool     root             = true;  // Is the user root?
    bool     is_taken         = false; // Is another culkan-admin working with this GPU?
    bool     broken           = false; // Do all calls fail?
    uint32_t refused_register = 0;     // the address of one that the driver lets nobody access
    bool     read_only        = false; // Do writes to registers have no effect?

    std::chrono::microseconds time_per_access{100}; // It takes longer if other programs use the driver, too.
    std::chrono::nanoseconds  time_per_register{1000};

    std::vector<int> programs = {4711}; // the processes that use this GPU with Culkan
    bool             may_look_into_programs = true;

    static constexpr int kDesktop = 100; // This one uses it without Culkan.

    // ---- What the tool did ----

    std::vector<std::string> opened;
    std::vector<TpcSet>      written; // each value that `skipped` got

    bool is_root() override { return root; }
    bool lock(int file) override;

    std::chrono::steady_clock::time_point now() override { return now_; }
    void                                  sleep(std::chrono::nanoseconds time) override { pass(time); }

    std::string read(const std::string &path) override;

protected:
    SimulatedGpu(const TpcSet &all_tpcs, uint32_t bits, uint32_t gpc_count, uint32_t chip_architecture,
                 uint32_t chip_implementation, TpcSet (*split_at)(unsigned))
        : working(all_tpcs), bits_per_gpc(bits), gpcs(gpc_count), architecture(chip_architecture),
          implementation(chip_implementation), split_at_(split_at) {}

    // Does what the tool has asked its driver for. The structures of both drivers have the same fields.
    template <typename Access> void access(Access *accesses, uint32_t count) {
        next();
        if (std::any_of(accesses, accesses + count, changes_skipped<Access>)) next_change();
        pass(time_per_access);
        for (uint32_t i = 0; i < count; i++) {
            Access    &access = accesses[i];
            const bool write  = access.operation == Access::kWrite;
            if (access.address == refused_register) access.status = 4; // ..._REG_OP_STATUS_INVALID_OFFSET
            else if (write) write_register(access.address, access.value, access.changed_bits);
            else access.value = read_register(access.address);
            pass(time_per_register);
        }
        if (host_is_stopped && calls_left_ > 0 && --calls_left_ == 0) finish_kernels();
    }

private:
    template <typename Access> static bool changes_skipped(const Access &access) {
        return access.operation == Access::kWrite && access.address / 32 * 32 == kSkippedTpcs;
    }

    static constexpr uint32_t kSkippedTpcs = 0x0040a220; // the registers with `skipped`, at a multiple of 32 bytes

    uint32_t read_register(uint32_t address);
    void     write_register(uint32_t address, uint32_t value, uint32_t changed_bits);
    void     write_skipped(uint32_t index, uint32_t value);
    void     pass(std::chrono::nanoseconds time);
    void     finish_kernels();
    bool     has_kernels() const { return compute.any() && !kernels_pause && !have_finished_; }

    // Would the GPU hang if this context left the engine now? Contexts without a quota never do that.
    bool would_hang() const { return has_kernels() && gpu_quota() < 256 && kept_off != skipped; }

    TpcSet (*split_at_)(unsigned quota);

    std::chrono::steady_clock::time_point now_, turn_start_;
    std::chrono::microseconds             turn_length_{};
    std::optional<uint32_t>               next_turn_; // the context that has the next one

    struct Context {
        TpcSet   compute, kept_off;
        uint32_t quota = 256;
    };
    std::map<uint32_t, Context> others_; // those that are not on the engine

    bool have_finished_ = false; // Have all kernels finished since Host has stopped?
    int  calls_left_    = 0;     // until they have
};

// An RTX 4090 with the driver for desktop and server GPUs.
class SimulatedRtx4090 : public SimulatedGpu {
public:
    SimulatedRtx4090() : SimulatedGpu(kRtx4090, 6, 11, 0x190, 0x2, rtx4090_split) {}

    uint32_t register_status = 0;      // what the driver says when someone wants to access registers
    uint32_t graphics_type   = 0xc997; // ADA_A

    // Is this a container with one of two GPUs? The driver lists both of them then, but there is only a file for this
    // one, /dev/nvidia1.
    bool in_container = false;

    bool has(const char *path) override;
    int  open(const char *path) override;
    int  call(int file, unsigned long request, void *arguments) override;
    bool write(const char *path, const char *text) override;

private:
    uint32_t    control(uint32_t type, uint32_t command, void *parameters, uint32_t size);
    const char *device_file() const { return in_container ? "/dev/nvidia1" : "/dev/nvidia0"; }

    std::vector<uint32_t> objects_; // the type of each object that was created; the first is number 1
};

// A Jetson AGX Orin with nvgpu.
class SimulatedOrin : public SimulatedGpu {
public:
    SimulatedOrin() : SimulatedGpu(kOrin, 4, 2, 0x170, 0xb, orin_split) {}

    // "allow_all". It should only be on during an access, because programs that start then can use all
    // registers from then on.
    bool allows_all_registers = false;
    bool settings_are_locked  = false; // Does every change of the driver's settings fail?

    // Can the GPU go to sleep? It would then lose what is in its registers.
    bool saves_power = true;

    bool has_debug_files = true; // Can the tool find out who uses the GPU?

    bool has(const char *path) override;
    int  open(const char *path) override;
    int  call(int file, unsigned long request, void *arguments) override;
    bool write(const char *path, const char *text) override;

    std::string read(const std::string &path) override;
};

// Keeps graphics off these TPCs, in the context that is there now.
bool skip(const culkan::admin::Gpu &gpu, const TpcSet &tpcs);

} // namespace test

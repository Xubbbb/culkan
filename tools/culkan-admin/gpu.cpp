#include "culkan-admin/gpu.h"

#include "common/error.h"
#include "culkan-admin/watch.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <functional>
#include <utility>

namespace culkan::admin {
namespace {

using namespace std::chrono_literals;
using tool::Error;

// How long to wait until a context has finished its kernels. If that took longer, the driver would think that the GPU
// hangs.
constexpr auto kPatience = 3s;

// When several contexts have work for the graphics engine, they take turns, for at least this long.
constexpr auto kTurn = 1000us;

// How long a single call waits: until some short kernels have finished, or while Host may go on.
constexpr auto kUntilFinished = 650us;
constexpr auto kMoment        = 250us;

// How much longer than the shortest one a sample can take when no other program uses the driver. That depends on
// whether the processors are busy or have to wake up.
constexpr auto kUsualDelay = 120us;

constexpr const char *kNotAccepted = "the GPU did not accept which TPCs graphics has to stay off";

// The first three have one bit for each TPC, in up to eight registers of 32 bits.
constexpr uint32_t kWorkingTpcs = 0x0040a200; // all TPCs that work
constexpr uint32_t kSkippedTpcs = 0x0040a220; // those that graphics has to stay off
constexpr uint32_t kComputeTpcs = 0x0040a240; // those that belong to compute work
constexpr uint32_t kMode        = 0x0040a264; // intra-SM or inter-SM
constexpr uint32_t kQuota       = 0x00405b38;
constexpr uint32_t kQuotaBits   = 0x1ff;      // The rest of that register is not for us.
constexpr uint32_t kActivity    = 0x00400380; // NV_PGRAPH_ACTIVITY0
constexpr uint32_t kAllBits     = UINT32_MAX;

// The GPU's own list of its engines, which exists since Ampere.
constexpr uint32_t kEnginesInfo = 0x000224fc; // NV_PTOP_DEVICE_INFO_CFG
constexpr uint32_t kEngines     = 0x00022800; // NV_PTOP_DEVICE_INFO2

// These two are relative to the address of the runlist, the list of contexts that Host works through.
constexpr uint32_t kStopHost    = 0x094; // NV_RUNLIST_SCHED_DISABLE
constexpr uint32_t kEngineState = 0x200; // NV_RUNLIST_ENGINE_STATUS0

// Registers that follow each other, to read them.
std::vector<Register> to_read(uint32_t address, uint32_t count) {
    std::vector<Register> registers;
    for (uint32_t i = 0; i < count; i++) registers.push_back({address + 4 * i});
    return registers;
}

// The registers that hold a set of TPCs, to replace it with this one.
std::vector<Register> to_write_set(uint32_t address, unsigned count, const TpcSet &tpcs) {
    std::vector<Register> registers;
    for (uint32_t i = 0; i < count; i++) {
        const TpcSet value = tpcs >> 32 * i & TpcSet(UINT32_MAX);
        registers.push_back({address + 4 * i, static_cast<uint32_t>(value.to_ulong()), kAllBits});
    }
    return registers;
}

// The set in these registers.
TpcSet set_from(const Register *first, unsigned count) {
    TpcSet tpcs;
    for (uint32_t i = 0; i < count; i++) tpcs |= TpcSet(first[i].value) << 32 * i;
    return tpcs;
}

void append(std::vector<Register> &registers, const std::vector<Register> &more) {
    registers.insert(registers.end(), more.begin(), more.end());
}

bool intra_sm_from(uint32_t mode) { return (mode & 3) == 2; }

// A context that has set no quota has a value here that is higher than any quota. And if the GPU cannot read
// a register, it returns a value that starts with 0xbad.
unsigned quota_from(uint32_t value, unsigned highest) {
    const unsigned quota = value & kQuotaBits;
    return value >> 20 == 0xbad || quota > highest ? 0 : quota;
}

// Which TPCs does graphics really stay off, now that all kernels have finished? Only these still count as compute TPCs.
// Or all TPCs do, if CUDA was alone in the end. Then the engine takes over what the register says at the next draw.
TpcSet kept_off_in(const Sample &now, const Board &board) {
    return now.compute == board.tpcs ? now.skipped : now.compute;
}

// Returns the address of the graphics engine's runlist.
uint32_t find_runlist(const Connection &connection) {
    std::vector<Register> info = {{kEnginesInfo}};
    connection.access(info);

    // The first register of an engine says what it is, and the third one where its runlist is. The highest bit
    // is set in all of them except for the last one.
    std::vector<Register> rows = to_read(kEngines, info[0].value >> 20);
    connection.access(rows);
    for (size_t i = 0, first = 0; i < rows.size(); i++) {
        const bool is_graphics = (rows[first].value >> 16 & 0x7fff) == 0;
        if (is_graphics && i == first + 2) return rows[i].value & 0x03fffc00;
        if (rows[i].value >> 31 == 0) first = i + 1;
    }
    throw Error("cannot find the runlist of the GPU's graphics engine");
}

std::optional<uint32_t> context_in(uint32_t engine_state) {
    constexpr uint32_t kIsThere = 1;
    if ((engine_state >> 13 & 7) != kIsThere) return {};
    return engine_state & 0xfff;
}

// Two units of the graphics engine deal with kernels: SKED decides which one is next, and CWD hands out its blocks.
// Both are empty when all kernels have finished.
bool has_kernels_in(uint32_t activity) {
    const uint32_t cwd = activity >> 15 & 7, sked = activity >> 18 & 7;
    return cwd != 0 || sked != 0;
}

} // namespace

// As long as this object exists, Host gives the graphics engine nothing new: no other context, and no more work. It
// only does that for a moment when go_on() lets it.
class Gpu::Pause {
public:
    explicit Pause(const Gpu &gpu) : gpu_(gpu), stop_host_(gpu.runlist_ + kStopHost) {}
    ~Pause() {
        try {
            gpu_.let_host_go_on();
        } catch (const Error &) {
            // The driver does not answer any more, so there is nothing left to do.
        }
    }
    Pause(const Pause &)            = delete;
    Pause &operator=(const Pause &) = delete;

    // Changes some registers, and gives kernels that run at this moment some time to finish. This stops Host each time,
    // because the driver for desktop GPUs may have let it go on.
    Sample stop(const std::vector<Register> &changes) const {
        std::vector<Register> registers = {{stop_host_, 1, kAllBits}};
        append(registers, changes);
        append(registers, wait(kUntilFinished));
        return gpu_.sample_after(registers);
    }

    // Lets Host go on for a moment, so that another context can get on the engine.
    Sample go_on() const {
        std::vector<Register> registers = {{stop_host_, 0, kAllBits}};
        append(registers, wait(kMoment));
        registers.push_back({stop_host_, 1, kAllBits});
        return gpu_.sample_after(registers);
    }

private:
    // To wait within a call, this just reads a register many times.
    std::vector<Register> wait(std::chrono::nanoseconds time) const {
        return std::vector<Register>(time / gpu_.time_per_register_, {kWorkingTpcs});
    }

    const Gpu     &gpu_;
    const uint32_t stop_host_;
};

Gpu::Gpu(System &system, const std::string &which) : system_(system), connection_(connect(system, which)) {
    const Connection::Description gpu = connection_->describe();
    if (!gpu.chip) throw Error("Culkan does not support the GPU at " + gpu.address);
    name_              = std::string(gpu.chip->name) + " at " + gpu.address;
    runlist_           = gpu.chip->architecture < kAmpere ? 0 : find_runlist(*connection_);
    registers_per_set_ = (gpu.gpcs * gpu.tpcs_per_gpc + 31) / 32;

    std::vector<Register> registers = to_read(kWorkingTpcs, registers_per_set_);
    connection_->access(registers);
    board_ = Board(set_from(registers.data(), registers_per_set_), gpu.tpcs_per_gpc);

    // If the bits did not mean what we think, we would most likely find another number of GPCs.
    if (board_.gpcs.size() != gpu.gpcs)
        throw Error("cannot tell which TPCs belong to which GPC on " + name_);

    // How long do a sample and a single register take? Other programs may use the driver as well, so only the shortest
    // of several tries counts.
    std::vector<Register>    many(500, {kWorkingTpcs});
    std::chrono::nanoseconds shortest = std::chrono::nanoseconds::max();
    for (int i = 0; i < 10; i++) {
        sample();
        const auto start = system_.now();
        connection_->access(many);
        shortest = std::min<std::chrono::nanoseconds>(shortest, system_.now() - start);
    }
    time_per_register_ = shortest / static_cast<int>(many.size());
}

Sample Gpu::sample() const {
    std::vector<Register> registers;
    const auto            start = system_.now();
    Sample                now   = sample_after(registers);
    now.time                    = system_.now() - start;
    shortest_time_              = std::min(shortest_time_, now.time);
    return now;
}

std::vector<int> Gpu::programs() const {
    const auto has_culkan = [&](int process) {
        errno                  = 0;
        const std::string maps = system_.read("/proc/" + std::to_string(process) + "/maps");
        if (maps.empty() && errno == EACCES) // Root may only look into other users' programs with this capability.
            throw Error("cannot see whether process " + std::to_string(process) +
                        " uses Culkan. In a container, this takes the capability SYS_PTRACE");
        return maps.find("/libculkan.so") != std::string::npos;
    };
    std::vector<int> found = connection_->processes();
    std::erase_if(found, std::not_fn(has_culkan));
    return found;
}

// Reads or changes some registers and then takes a sample, all in the same call. So as little as possible happens in
// between.
Sample Gpu::sample_after(std::vector<Register> &registers) const {
    // The first two have to fit to the rest.
    if (runlist_ != 0) registers.push_back({runlist_ + kEngineState});
    registers.push_back({kActivity});
    const size_t first = registers.size();
    append(registers, to_read(kComputeTpcs, registers_per_set_));
    append(registers, to_read(kSkippedTpcs, registers_per_set_));
    append(registers, {{kMode}, {kQuota}});
    connection_->access(registers);

    const Register *compute = &registers[first];
    const Register *skipped = compute + registers_per_set_;
    const Register *others  = skipped + registers_per_set_;
    return {.compute     = set_from(compute, registers_per_set_),
            .skipped     = set_from(skipped, registers_per_set_),
            .intra_sm    = intra_sm_from(others[0].value),
            .quota       = quota_from(others[1].value, max_quota(board_.topology())),
            .context     = runlist_ == 0 ? 0 : context_in(compute[-2].value),
            .has_kernels = has_kernels_in(compute[-1].value)};
}

// For each context, the graphics engine has its own record of the TPCs that graphics stays off. It only takes over a
// new value from the register when kernels finish on the TPCs in question. And if both do not agree when a context
// leaves the engine with a kernel that has not finished, the GPU hangs. This applies to all programs with Culkan,
// because their kernels share a context with graphics. A single register cannot agree with the records of several
// programs, so it only changes while there is just one.
//
// So before Host goes on, this function makes the register say what the engine does. kComputeTpcs shows that while the
// context is there and has finished its kernels. If it has just left when the change comes, the others may go on until
// it is back. Just taking the change back is not enough then: that has also led to hangs.
//
// As much as possible happens in a single call. When Host has stopped, there are soon no more kernels. And when another
// program creates or destroys a context, the driver for desktop GPUs takes the current one off the engine and lets Host
// go on. It can do that between two calls, but not during one.
bool Gpu::skip_graphics(const TpcSet &tpcs, std::optional<uint32_t> context) const {
    if (!context || programs().size() != 1) return false;
    if (!can_stop_host()) {
        write_skipped(tpcs);
        return true;
    }
    const TpcSet before = sample().skipped;
    if (!wait_for_kernels(*context, tpcs)) return false;

    const StopSignals signals; // They have to wait until Host goes on, or the GPU would have nothing to do.
    const Pause       pause(*this);
    const auto        write = [&](const TpcSet &value) {
        return pause.stop(to_write_set(kSkippedTpcs, registers_per_set_, value));
    };
    Sample now = write(tpcs);
    if (now.skipped != tpcs) throw Error(kNotAccepted);
    for (const auto end = system_.now() + kPatience; system_.now() < end;) {
        if (now.context != context) {
            now = pause.go_on();
        } else if (now.has_kernels) {
            now = pause.stop({});
        } else {
            const TpcSet kept_off = kept_off_in(now, board_);
            if (now.skipped == kept_off) return kept_off == tpcs;
            now = write(kept_off);
        }
    }

    // The program has just ended, or a kernel takes too long. In both cases, the engine has not followed.
    write(before);
    return false;
}

// Waits for a good moment to change these TPCs: CUDA has all of them, and the context will not leave soon. Returns
// false if there is none for some time.
bool Gpu::wait_for_kernels(uint32_t context, const TpcSet &tpcs) const {
    auto start    = system_.now(); // of its turn, or later
    bool is_exact = false;
    for (const auto end = start + 50ms; system_.now() < end;) { // Long draws of others can take some of this time.
        // If a look takes longer than usual, other programs are using the driver, too. Then the change would also have
        // to wait for them, and it could come too late.
        const Sample now     = sample();
        const bool   is_slow = now.time > shortest_time_ + kUsualDelay;
        if (now.context != context || is_slow) {
            start    = system_.now();
            is_exact = now.context != context;
            continue;
        }

        // If the context stays for longer than its turn, nobody else wants to have the engine.
        const auto time        = system_.now() - start;
        const bool stays       = (is_exact && time > kTurn / 3 && time < kTurn * 2 / 3) || time > kTurn * 3 / 2;
        const bool cuda_has_it = now.has_kernels && (tpcs & ~now.compute).none();
        if (stays && cuda_has_it) return true;
    }
    return false;
}

bool Gpu::reset() const {
    if (!programs().empty()) return false;
    write_skipped({});
    return true;
}

void Gpu::let_host_go_on() const {
    if (!can_stop_host()) return;
    std::vector<Register> registers = {{runlist_ + kStopHost, 0, kAllBits}};
    connection_->access(registers);
}

void Gpu::write_skipped(const TpcSet &tpcs) const {
    std::vector<Register> registers = to_write_set(kSkippedTpcs, registers_per_set_, tpcs);
    connection_->access(registers);
    if (sample().skipped != tpcs) throw Error(kNotAccepted);
}

bool Gpu::replace_quota(uint32_t context, unsigned quota, unsigned by, std::chrono::milliseconds patience) const {
    // The register belongs to the context that is on the engine, so this has to wait for the right one.
    for (const auto end = system_.now() + patience; system_.now() < end; system_.sleep(100us)) {
        if (sample().context != context) continue;
        const StopSignals signals;
        const Pause       pause(*this);
        const Sample      now = pause.stop({});
        if (now.context != context) continue;
        if (now.quota != quota) return false;
        std::vector<Register> registers = {{runlist_ + kEngineState}, {kQuota}, {kQuota, by, kQuotaBits}};
        connection_->access(registers);
        if (context_in(registers[0].value) == context) return true;

        // The driver has just let Host go on, so this was the quota of another context. It gets its own one back.
        registers = {{kQuota, registers[1].value & kQuotaBits, kQuotaBits}};
        connection_->access(registers);
    }
    return false;
}

} // namespace culkan::admin

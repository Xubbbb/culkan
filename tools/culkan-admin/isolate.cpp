#include "culkan-admin/isolate.h"

#include "common/text.h"

#include <algorithm>
#include <chrono>
#include <ostream>
#include <vector>

namespace culkan::admin {
namespace {

// All of these are numbers of samples. There is one about every millisecond.

// How often a split has to be seen in a row before it counts. While the GPU changes the split, single samples
// can show the right number of TPCs, but not the final ones. Samples with another number are left out, because
// one side has nothing to do now and then.
constexpr unsigned kSteadySplit = 10;

// How often a lower quota has to be seen in a row before graphics gets all TPCs back.
constexpr unsigned kSteadyQuota = 10;

// How often other contexts have to be there in a row until it is time to look for the program.
constexpr unsigned kMissing = 100;

bool every_gpc_has_a_tpc_outside(const TpcSet &tpcs, const Board &board) {
    for (const TpcSet &gpc : board.gpcs)
        if ((gpc & ~tpcs).none()) return false;
    return true;
}

// Does this sample show kernels of the program with this context? If we do not know its context, it is one with a
// quota. Ordinary CUDA programs have none, and programs with async compute are in intra-SM mode.
bool has_kernels_of(std::optional<uint32_t> context, const Sample &now) {
    if (!now.context || !now.has_kernels || now.intra_sm) return false;
    return context ? now.context == context : now.quota != 0;
}

} // namespace

const char *const kStillIsolated =
    "Graphics still stays off some TPCs. Changing this now could hang the GPU, because the kernels of\n"
    "the program pause, it is in intra-SM mode, or another program uses Culkan as well. When that is over\n"
    "or the program has ended, run culkan-admin isolate --clear";

std::string problem_with(const TpcSet &tpcs, unsigned quota, const Board &board) {
    if ((tpcs & ~board.tpcs).any()) return "the GPU shows TPCs that it does not have";
    if (tpcs.count() != quota) return "the number of TPCs does not fit the quota";
    if (!every_gpc_has_a_tpc_outside(tpcs, board))
        return "a GPC would have no TPC left for graphics, which hangs the GPU";
    return "";
}

TpcSet Isolation::next(const Sample &now) {
    const bool is_other = context_ && now.context != context_;
    other_samples_      = is_other ? other_samples_ + 1 : 0;
    if (is_other || !now.context) return current_.tpcs; // Without a context, it can be a mixture of two.

    learn(now);
    if (now.has_kernels) lower_samples_ = now.quota < current_.quota && !now.intra_sm ? lower_samples_ + 1 : 0;
    if (lower_samples_ >= kSteadyQuota) current_ = {};
    return current_.tpcs;
}

bool Isolation::is_missing() const { return other_samples_ != 0 && other_samples_ % kMissing == 0; }

void Isolation::forget() {
    context_.reset();
    current_       = {};
    other_samples_ = 0;
}

void Isolation::learn(const Sample &now) {
    const bool cuda_is_visible = now.skipped.none() || (now.compute & ~now.skipped).any();
    if (!cuda_is_visible || now.intra_sm || now.quota == 0 || now.compute.count() != now.quota) return;
    split_samples_ = now.compute == split_ ? split_samples_ + 1 : 1;
    split_         = now.compute;
    if (split_samples_ < kSteadySplit) return;
    const std::string problem = problem_with(split_, now.quota, board_);
    current_                  = {now.quota, problem.empty() ? split_ : TpcSet(), problem};
    context_                  = now.context;
}

std::string Isolation::state() const {
    if (current_.quota == 0)
        return "Waiting until exactly one program uses Culkan, and runs CUDA and graphics at the same time "
               "with a quota. Graphics can use all TPCs.";
    const std::string quota = "Quota " + std::to_string(current_.quota) + ": ";
    if (!current_.problem.empty())
        return quota + "graphics can use all TPCs, because " + current_.problem + ".";
    return quota + "graphics stays off CUDA's " + tool::number_of("TPC", current_.quota) + ".";
}

bool isolate(const Gpu &gpu, TimeLimit limit, std::ostream &out) {
    const StopSignals signals; // They have to wait until the register is clear again.
    Isolation         isolation(gpu.board());
    std::string       printed;

    std::vector<int> programs; // The one with the isolated context is among them.
    const auto       have_ended = [&] {
        const std::vector<int> all = gpu.programs();
        return std::find_first_of(programs.begin(), programs.end(), all.begin(), all.end()) == programs.end();
    };

    clear(gpu); // A killed tool may have left something behind.
    try {
        watch(gpu, signals, limit, [&](const Sample &now) {
            if (isolation.is_missing() && have_ended()) {
                isolation.forget();
                programs.clear();
            }
            const TpcSet tpcs = isolation.next(now);
            if (now.skipped != tpcs) {
                const bool is_done = tpcs.none() ? clear(gpu, isolation.context())
                                                 : gpu.skip_graphics(tpcs, isolation.context());
                if (!is_done) return; // It may work after the next sample.
            }
            if (isolation.state() != printed) out << (printed = isolation.state()) << std::endl;
            if (isolation.context() && programs.empty()) programs = gpu.programs();
        });
    } catch (...) {
        clear(gpu, isolation.context());
        throw;
    }
    const bool is_clear = clear(gpu, isolation.context());
    out << "Stopped. " << (is_clear ? "Graphics can use all TPCs again." : kStillIsolated) << std::endl;
    return is_clear;
}

bool clear(const Gpu &gpu, std::optional<uint32_t> context) {
    using namespace std::chrono_literals;
    System &system = gpu.system();
    gpu.let_host_go_on();

    unsigned lent_quota = 0, own_quota = 0; // of the program, while it has another one
    bool     is_clear = false;
    auto     seen     = system.now();
    for (const auto end = seen + 3s; !is_clear && system.now() < end; system.sleep(1ms)) {
        const Sample now = gpu.sample();
        if (now.skipped.none()) {
            is_clear = true;
            break;
        }

        if (!has_kernels_of(context, now)) {
            if (system.now() < seen + 500ms) continue;
            is_clear = gpu.reset(); // The program may have ended.
            seen     = system.now();
            continue;
        }
        context = now.context;
        seen    = system.now();

        // Graphics gets TPCs back when kernels finish on exactly those. So with a lower quota, CUDA needs the old one
        // once more. And if it has more TPCs than that, graphics first has to stay off all of them.
        const auto count = static_cast<unsigned>(now.skipped.count());
        if (gpu.can_stop_host() && now.quota != 0 && now.quota < count) {
            if (!gpu.replace_quota(*context, now.quota, count, 10ms)) continue;
            own_quota  = now.quota;
            lent_quota = count;
        } else if (now.compute != now.skipped && every_gpc_has_a_tpc_outside(now.compute, gpu.board())) {
            gpu.skip_graphics(now.compute, context);
        } else {
            is_clear = gpu.skip_graphics({}, context);
        }
    }
    if (own_quota != 0) gpu.replace_quota(*context, lent_quota, own_quota, 3s); // This is worth waiting for.
    return is_clear;
}

} // namespace culkan::admin

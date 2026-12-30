// One GPU, and the registers that show which TPCs work for whom.
//
// The registers have the same addresses on all GPUs of the Turing, Ampere and Ada generations.
#pragma once

#include "culkan-admin/connection.h"
#include "culkan-admin/tpcs.h"

#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace culkan::admin {

// What the registers show at one moment.
struct Sample {
    // The TPCs that belong to compute work. Those that graphics stays off count as well, even if no compute work runs
    // there.
    TpcSet compute;

    // The TPCs that graphics has to stay off.
    TpcSet skipped;

    // Do graphics and compute work run in the same SMs? Quotas have no effect then.
    bool intra_sm = false;

    // The quota of the context that is running, or 0 if it has none.
    unsigned quota = 0;

    // Which context is on the graphics engine? There is none while the engine changes it, and then the other values
    // here can belong to either one. (Before Ampere, we do not know the context, and this is always 0.)
    std::optional<uint32_t> context;

    // Does this context have kernels (or compute shaders) that have not finished?
    bool has_kernels = false;

    // How long it took to get this sample. It takes longer while other programs use the driver, too.
    std::chrono::nanoseconds time{};
};

class Gpu {
public:
    // `which` is the same as for connect(). Throws if there is no such GPU, if the user is not root, or if Culkan
    // does not support the GPU.
    explicit Gpu(System &system, const std::string &which = "");

    const std::string &name() const { return name_; } // such as "AD102 at 0000:01:00.0"
    const Board       &board() const { return board_; }
    System            &system() const { return system_; }

    Sample sample() const;

    // The processes that use this GPU for graphics, with Culkan. Throws if that cannot be seen.
    std::vector<int> programs() const;

    // Can this class stop Host? Without that, it changes the register at any moment, which could hang the GPU. We have
    // not tested that.
    bool can_stop_host() const { return runlist_ != 0; } // true since Ampere

    // Keeps graphics off these TPCs, and off no others, until someone changes it again. This applies to all programs
    // with Culkan.
    //
    // It takes kernels that run in this context, and its program has to be the only one with Culkan. Returns false if
    // that is not the case, or if it has not worked, or only for a part of the TPCs.
    bool skip_graphics(const TpcSet &tpcs, std::optional<uint32_t> context) const;

    // Lets graphics use all TPCs again without any kernels. As long as a program uses Culkan, this does nothing and
    // returns false, because it could hang the GPU.
    bool reset() const;

    // Lets the engine get new work again, in case a tool was killed just while it had stopped that.
    void let_host_go_on() const;

    // Gives a context another quota instead of this one. Returns false if the program has already set another one,
    // or if the context does not get on the engine in time. This takes can_stop_host().
    bool replace_quota(uint32_t context, unsigned quota, unsigned by, std::chrono::milliseconds patience) const;

private:
    class Pause;
    Sample sample_after(std::vector<Register> &registers) const;
    bool   wait_for_kernels(uint32_t context, const TpcSet &tpcs) const;
    void   write_skipped(const TpcSet &tpcs) const;

    System                           &system_;
    std::unique_ptr<const Connection> connection_;
    std::string                       name_;
    Board                             board_;
    uint32_t                          runlist_           = 0; // its address, or 0 if we do not know it
    unsigned                          registers_per_set_ = 0; // how many it takes for one bit per TPC

    // The shortest times so far: for a sample, and for each register in a call with many
    mutable std::chrono::nanoseconds shortest_time_     = std::chrono::nanoseconds::max();
    std::chrono::nanoseconds         time_per_register_ = std::chrono::nanoseconds::max();
};

} // namespace culkan::admin

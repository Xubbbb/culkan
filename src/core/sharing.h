// Sharing: CUDA's channels run inside the graphics context, so the GPU does not have to switch
// between two contexts.
//
// This class decides whether a CUDA context on one GPU should join, and remembers what happened. How
// CUDA joins is up to the driver backend, which reports what it sees and asks before it acts. Three
// rules are the same for every driver:
//
//   - CUDA can only join a graphics context that already exists when CUDA starts. A CUDA context
//     that has started on its own cannot be moved later.
//   - All or nothing: while one CUDA context runs on its own, new ones do too. The GPU has to switch
//     between contexts anyway then, and preparing a graphics context for sharing costs it a little.
//   - If a step fails, CUDA runs in its own context, as it would without Culkan.
#pragma once

#include "culkan/culkan.h"

#include <cstdint>
#include <map>
#include <mutex>

namespace culkan {

// The backend's own number for a CUDA context.
using CudaContext = uint64_t;

class Sharing {
public:
    explicit Sharing(bool switched_on) : switched_on_(switched_on) {}

    // ---- What the backend asks ----

    // A graphics context is being created. Should it be prepared for sharing?
    bool wanted() const;

    // ---- What the backend reports ----

    // The graphics context has been prepared, so CUDA can join it.
    void graphics_ready();

    // The graphics context is about to be destroyed. CUDA contexts inside it keep working, but they
    // share with nobody.
    void graphics_gone();

    // CUDA is creating a context. Returns true if its channels should join the graphics context.
    bool cuda_starting(CudaContext context);

    // The CUDA context could not join after all. Also for when cuda_starting() returned false and
    // the backend knows a better reason.
    void join_failed(CudaContext context, culkan_reason_t why);

    // One more channel of the CUDA context runs inside the graphics context.
    void channel_joined(CudaContext context);

    // The CUDA context was destroyed.
    void cuda_gone(CudaContext context);

    // Sharing cannot work on this GPU at all.
    void rule_out(culkan_reason_t why);

    // ---- For the status ----

    struct Status {
        culkan_state_t  state;
        culkan_reason_t reason;   // why a CUDA context runs on its own, if one does
        unsigned        channels; // how many CUDA channels run inside the graphics context
    };
    Status status() const;

private:
    struct Context {
        bool     joined   = false; // shares with graphics now
        unsigned channels = 0;
    };

    bool any_on_its_own() const;

    const bool                     switched_on_;
    mutable std::mutex             mutex_; // protects everything below
    culkan_reason_t                ruled_out_      = CULKAN_NO_REASON;
    bool                           graphics_ready_ = false;
    std::map<CudaContext, Context> contexts_;
    culkan_reason_t                why_on_its_own_ = CULKAN_NO_REASON;
};

} // namespace culkan

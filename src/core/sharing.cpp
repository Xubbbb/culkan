#include "core/sharing.h"

#include <algorithm>

namespace culkan {

bool Sharing::any_on_its_own() const {
    return std::any_of(contexts_.begin(), contexts_.end(),
                       [](const auto &entry) { return !entry.second.joined; });
}

bool Sharing::wanted() const {
    std::lock_guard lock(mutex_);
    return switched_on_ && !ruled_out_ && !graphics_ready_ && !any_on_its_own();
}

void Sharing::rule_out(culkan_reason_t why) {
    std::lock_guard lock(mutex_);
    ruled_out_ = why;
}

void Sharing::graphics_ready() {
    std::lock_guard lock(mutex_);
    graphics_ready_ = true;
}

void Sharing::graphics_gone() {
    std::lock_guard lock(mutex_);
    graphics_ready_ = false;
    for (auto &[id, context] : contexts_) {
        if (!context.joined) continue;
        context.joined   = false;
        context.channels = 0;
        why_on_its_own_  = CULKAN_GRAPHICS_CLOSED;
    }
}

bool Sharing::cuda_starting(CudaContext context) {
    std::lock_guard lock(mutex_);
    const bool possible            = switched_on_ && !ruled_out_;
    const bool others_on_their_own = any_on_its_own();
    const bool join                = possible && graphics_ready_ && !others_on_their_own;
    contexts_[context]             = {.joined = join};
    if (possible && !graphics_ready_ && !others_on_their_own)
        why_on_its_own_ = CULKAN_CUDA_STARTED_FIRST;
    return join;
}

void Sharing::join_failed(CudaContext context, culkan_reason_t why) {
    std::lock_guard lock(mutex_);
    contexts_[context] = {.joined = false}; // Channels that have joined before stay where they are.
    why_on_its_own_    = why;
}

void Sharing::channel_joined(CudaContext context) {
    std::lock_guard lock(mutex_);
    const auto found = contexts_.find(context);
    if (found != contexts_.end() && found->second.joined) found->second.channels++;
}

void Sharing::cuda_gone(CudaContext context) {
    std::lock_guard lock(mutex_);
    contexts_.erase(context);
    if (!any_on_its_own()) why_on_its_own_ = CULKAN_NO_REASON;
}

Sharing::Status Sharing::status() const {
    std::lock_guard lock(mutex_);
    if (!switched_on_) return {CULKAN_OFF, CULKAN_NO_REASON, 0};
    if (ruled_out_) return {CULKAN_INACTIVE, ruled_out_, 0};

    unsigned channels = 0;
    for (const auto &[id, context] : contexts_) channels += context.channels;

    const culkan_state_t state = channels > 0       ? CULKAN_ACTIVE
                                 : any_on_its_own() ? CULKAN_INACTIVE
                                                    : CULKAN_WAITING;
    return {state, why_on_its_own_, channels};
}

} // namespace culkan

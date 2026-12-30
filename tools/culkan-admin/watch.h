// Looks at a GPU again and again, until the time is over or the user stops the tool.
#pragma once

#include "culkan-admin/gpu.h"

#include <chrono>
#include <csignal>
#include <functional>
#include <optional>

namespace culkan::admin {

// Holds back the signals that would end the tool, such as the one from Ctrl+C. As long as this object
// exists, they only make wait() return, so the tool can put everything back in order first.
class StopSignals {
public:
    StopSignals();
    ~StopSignals();
    StopSignals(const StopSignals &) = delete;
    StopSignals &operator=(const StopSignals &) = delete;

    // Waits for this long, or until a signal arrives. Returns true if one has.
    bool wait(std::chrono::nanoseconds time) const;

private:
    sigset_t signals_;
    sigset_t blocked_before_;
};

// No value means that only a signal ends it.
using TimeLimit = std::optional<std::chrono::milliseconds>;

// Passes a new sample to `look` about every millisecond.
void watch(const Gpu &gpu, const StopSignals &signals, TimeLimit limit,
           const std::function<void(const Sample &)> &look);

} // namespace culkan::admin

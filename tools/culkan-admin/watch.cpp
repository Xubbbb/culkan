#include "culkan-admin/watch.h"

#include <ctime>

namespace culkan::admin {

StopSignals::StopSignals() {
    // All signals, except those that would not end or stop the tool.
    sigfillset(&signals_);
    for (const int harmless : {SIGCHLD, SIGCONT, SIGURG, SIGWINCH}) sigdelset(&signals_, harmless);
    pthread_sigmask(SIG_BLOCK, &signals_, &blocked_before_);
}

StopSignals::~StopSignals() { pthread_sigmask(SIG_SETMASK, &blocked_before_, nullptr); }

bool StopSignals::wait(std::chrono::nanoseconds time) const {
    const auto     seconds = std::chrono::duration_cast<std::chrono::seconds>(time);
    const timespec timeout{seconds.count(), (time - seconds).count()};
    return sigtimedwait(&signals_, nullptr, &timeout) > 0;
}

void watch(const Gpu &gpu, const StopSignals &signals, TimeLimit limit,
           const std::function<void(const Sample &)> &look) {
    using Clock      = std::chrono::steady_clock;
    const auto start = Clock::now();
    do {
        look(gpu.sample());
    } while (!signals.wait(std::chrono::milliseconds(1)) && (!limit || Clock::now() - start < *limit));
}

} // namespace culkan::admin

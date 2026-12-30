#include "drivers/own_channel.h"

#include "core/log.h"

#include <atomic>
#include <thread>
#include <utility>

namespace culkan {
namespace {

// If a send has been waiting for so long, the GPU is probably stuck.
constexpr auto kPatience = std::chrono::seconds(1);

template <typename Commands> void append(std::vector<uint32_t> &all, const Commands &more) {
    all.insert(all.end(), more.begin(), more.end());
}

} // namespace

OwnChannel::OwnChannel(std::string context, Topology gpu, uint32_t compute_type,
                           const Partition &partition)
    : context_(std::move(context)), gpu_(gpu), compute_type_(compute_type), partition_(partition) {}

// ---- Opening and closing ----

void OwnChannel::open() {
    finished_ = create();
    if (!finished_) {
        log_error("Culkan has no channel in the graphics context %s, so the mode and the quota have no effect",
                  context_.c_str());
        remove(/*gpu_is_stuck=*/false);
        state_ = State::Failed;
        return;
    }
    log_info("opened Culkan's channel in the graphics context %s", context_.c_str());
    state_ = State::Open;
}

void OwnChannel::close() {
    std::lock_guard lock(mutex_);
    if (state_ == State::Open || state_ == State::Stopped) {
        log_info("closing Culkan's channel in the graphics context %s after %u sends", context_.c_str(), sent_);
        remove(state_ == State::Open && !wait_until_waiting(0));
    }
    state_ = State::Closed;
}

// ---- Sending ----

void OwnChannel::send() {
    std::lock_guard lock(mutex_);
    send_setting(/*repeat=*/true);
}

void OwnChannel::send_with_mode() {
    std::lock_guard lock(mutex_);
    mode_.reset();
    send_setting(/*repeat=*/true);
}

void OwnChannel::catch_up() {
    std::lock_guard lock(mutex_);
    send_setting(/*repeat=*/false);
}

// Sends the setting if the GPU has not got it yet, or if it is to be repeated.
void OwnChannel::send_setting(bool repeat) {
    const std::optional<Partition::Setting> setting = partition_.setting_for(gpu_);
    if (!setting) return;
    if (state_ == State::NotOpenYet) open();
    if (state_ != State::Open) return;

    // The GPU has to finish its work before it changes the mode, so only send that if it is needed.
    const bool is_new    = setting != setting_;
    const bool with_mode = setting->mode != mode_;

    // The GPU runs one send after the other. If two are waiting, it has not started the last one yet, so that
    // one will still replace whatever Vulkan has set until now.
    if (!is_new && !with_mode && (!repeat || waiting() > 1)) return;

    std::vector<uint32_t> commands;
    if (with_mode) append(commands, mode_commands(setting->mode, compute_type_));
    if (setting->quota) append(commands, quota_commands(*setting->quota, setting->cap));
    if (!commands.empty()) {
        if (!push(commands)) return;
        log_debug("send %u in the graphics context %s: quota %u%s", sent_, context_.c_str(),
                  setting->quota.value_or(0), with_mode ? " and the mode" : "");
    }

    mode_ = setting->mode;
    if (is_new) {
        setting_      = setting;
        setting_sent_ = sent_;
    }
}

void OwnChannel::take_macro_engine() {
    if (!run_for_macro_engine(take_macro_engine_commands()))
        log_error("a CUDA context ends in the graphics context %s, and the GPU may fault if Vulkan uses async "
                  "compute there again",
                  context_.c_str());
}

void OwnChannel::drop_macro_engine_state() {
    if (!run_for_macro_engine(drop_macro_engine_state_commands()))
        log_error("Vulkan leaves the graphics context %s to CUDA, and the GPU may fault if CUDA clears memory there",
                  context_.c_str());
}

bool OwnChannel::run_for_macro_engine(const std::array<uint32_t, 2> &commands) {
    std::lock_guard lock(mutex_);
    if (state_ == State::NotOpenYet) open();
    if (state_ == State::Closed) return true; // Vulkan has left, and the engine does not save its state any more.
    if (state_ != State::Open || !push({commands.begin(), commands.end()}) || !wait_until_waiting(0)) return false;
    log_debug("send %u in the graphics context %s: the macro engine", sent_, context_.c_str());
    return true;
}

// Makes one send. Returns false if that fails.
bool OwnChannel::push(const std::vector<uint32_t> &commands) {
    std::vector<uint32_t> all;
    if (sent_ == 0) append(all, object_commands(compute_type_));
    append(all, commands);
    append(all, report_commands(finished_->on_gpu, sent_ + 1));
    const Submitted submitted = submit(all);
    if (submitted == Submitted::Yes) {
        sent_at_[sent_ % kMostWaiting] = Clock::now();
        sent_++;
    }
    if (submitted == Submitted::Refused) {
        log_error("the GPU does not accept Culkan's commands any more, so the mode and the quota do not change");
        state_ = State::Stopped;
    }
    return submitted == Submitted::Yes;
}

// ---- What the GPU has done ----

uint32_t OwnChannel::waiting() const {
    return sent_ - std::atomic_ref(*finished_->on_cpu).load(std::memory_order_acquire);
}

// Has a send been waiting for so long that it makes no sense to wait? The GPU may still run it later, because
// a new mode has to wait until CUDA's kernels have finished.
bool OwnChannel::is_stuck() const {
    const uint32_t count = waiting();
    return count > 0 && Clock::now() - sent_at_[(sent_ - count) % kMostWaiting] > kPatience;
}

bool OwnChannel::wait_until_waiting(uint32_t most) {
    while (waiting() > most) {
        if (is_stuck()) {
            if (!std::exchange(said_that_it_is_stuck_, true))
                log_error("the GPU does not run Culkan's commands");
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    return true;
}

std::unique_lock<std::mutex> OwnChannel::keep_quiet() {
    std::unique_lock lock(mutex_);
    if (state_ == State::Open) wait_until_waiting(0);
    return lock;
}

Driver::PartitionStatus OwnChannel::status() {
    std::lock_guard lock(mutex_);
    send_setting(/*repeat=*/false);
    if (state_ == State::Failed) return {CULKAN_INACTIVE, CULKAN_DRIVER_REFUSED};
    if (state_ == State::Stopped) return {CULKAN_INACTIVE, CULKAN_GPU_NOT_RESPONDING};
    if (state_ != State::Open) return {CULKAN_WAITING, CULKAN_NO_REASON};

    const bool was_sent = setting_ && setting_ == partition_.setting_for(gpu_);
    if (was_sent && waiting() <= sent_ - setting_sent_) return {CULKAN_ACTIVE, CULKAN_NO_REASON};
    if (is_stuck()) return {CULKAN_INACTIVE, CULKAN_GPU_NOT_RESPONDING};
    return {CULKAN_WAITING, CULKAN_NO_REASON};
}

} // namespace culkan

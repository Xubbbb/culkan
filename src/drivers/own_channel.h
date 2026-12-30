// Culkan's own channel in a graphics context.
//
// It sets the mode and the quota. Both belong to the context as a whole, so a command on this channel changes
// them for Vulkan's and CUDA's channels too. It also cleans up after a CUDA context that ends.
//
// This class decides what to send, and when to be quiet. docs/architecture.md explains the rules ("How a
// setting reaches the GPU", "When one side ends"). How a channel is created, and how commands get to
// the GPU, depends on the kernel driver. So each backend has a class for that, which is derived from this one.
#pragma once

#include "arch/commands.h"
#include "core/driver.h"
#include "core/partition.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace culkan {

// Has the GPU got some commands? If there was no room for them, it makes sense to try again later.
enum class Submitted { Yes, NoRoom, Refused };

class OwnChannel {
public:
    virtual ~OwnChannel() = default;

    // Sends the current setting. If the GPU has it already, this repeats it, because Vulkan's driver may
    // have replaced it. The first time, this opens the channel. While partitioning is off, it does nothing.
    void send();

    // Does the same when Vulkan's driver may have replaced the mode as well.
    void send_with_mode();

    // The next two return when the GPU has done it. They open the channel if it is not open yet, also while
    // partitioning is off.
    //
    // Before a subcontext of CUDA ends, this takes the GPU's macro engine into the subcontext of this channel.
    void take_macro_engine();

    // Before Vulkan leaves the context to CUDA, this makes the macro engine drop its state instead of saving it.
    void drop_macro_engine_state();

    // Waits until the GPU has run everything that was sent, unless it is stuck. Nothing more is sent while
    // the returned lock is held.
    std::unique_lock<std::mutex> keep_quiet();

    // Closes the channel for good.
    void close();

    // Sends the setting if there was no room for it before.
    void catch_up();

    // Has the GPU carried out the current setting?
    Driver::PartitionStatus status();

protected:
    // `context` is what the log calls the graphics context.
    OwnChannel(std::string context, Topology gpu, uint32_t compute_type, const Partition &partition);

    // ---- What a backend does. The lock is held in the meantime. ----

    // A word in memory that the CPU and the GPU share. The GPU's address is one in the channel's address
    // space.
    struct SharedWord {
        uint32_t *on_cpu;
        uint64_t  on_gpu;
    };

    // Creates the channel, and returns a word that is 0. The GPU will write the number of each send there
    // when it has finished it. Returns nothing if the driver refuses a step.
    virtual std::optional<SharedWord> create() = 0;

    // Removes what create() has created, even if that was not everything. If the GPU is stuck, some commands
    // may still be waiting in the channel.
    virtual void remove(bool gpu_is_stuck) = 0;

    // Gives commands to the GPU. There can be kMostWords of them.
    virtual Submitted submit(const std::vector<uint32_t> &commands) = 0;

    static constexpr size_t kMostWords = (sizeof(object_commands({})) + sizeof(mode_commands({}, {})) +
                                          sizeof(quota_commands({}, {})) + sizeof(report_commands({}, {}))) /
                                         sizeof(uint32_t);

    // ---- What a backend can use while the lock is held ----

    // How many sends the GPU has not finished yet. A backend must not let more than kMostWaiting wait.
    uint32_t waiting() const;

    static constexpr uint32_t kMostWaiting = 128;

    // Waits until there are no more than that. Returns false if the GPU is stuck.
    bool wait_until_waiting(uint32_t most);

    std::mutex mutex_; // protects everything, and keeps the sends in order

private:
    using Clock = std::chrono::steady_clock;

    enum class State {
        NotOpenYet,
        Open,
        Failed,  // The driver has refused to open it.
        Stopped, // The driver does not accept commands for it any more.
        Closed,
    };

    void open();
    bool run_for_macro_engine(const std::array<uint32_t, 2> &commands);
    void send_setting(bool repeat);
    bool push(const std::vector<uint32_t> &commands);
    bool is_stuck() const;

    const std::string context_;
    const Topology    gpu_;
    const uint32_t    compute_type_;
    const Partition  &partition_;

    State                     state_ = State::NotOpenYet;
    std::optional<SharedWord> finished_; // the number of the last send that the GPU has finished

    uint32_t                                    sent_ = 0; // It may overflow, so only differences count.
    std::array<Clock::time_point, kMostWaiting> sent_at_;  // when each of the last sends was made
    bool                                        said_that_it_is_stuck_ = false;

    std::optional<Partition::Setting> setting_;          // the last one that was sent,
    uint32_t                          setting_sent_ = 0; // and the number of the send that brought it first
    std::optional<culkan_mode_t>      mode_; // after all sends, or nothing if Vulkan may have replaced it
};

} // namespace culkan

#include "drivers/nvgpu/own_channel.h"

#include "core/log.h"

#include <algorithm>
#include <new>
#include <string>

namespace culkan::nvgpu {
namespace {

constexpr uint32_t kSlots        = 32;  // how many sends can wait at the same time
constexpr uint32_t kWordsPerSlot = 16;
constexpr uint32_t kRingEntries  = 128; // two for each send, and some that the driver keeps free

} // namespace

// The page of memory that the channel shares with the GPU.
struct NvgpuOwnChannel::SharedMemory {
    uint32_t finished; // the number of the last send that the GPU has finished. The GPU writes it.
    uint32_t unused[kWordsPerSlot - 1];
    uint32_t sends[kSlots][kWordsPerSlot];
};

NvgpuOwnChannel::NvgpuOwnChannel(const Place &place, const Calls &calls, const Partition &partition)
    : OwnChannel(std::to_string(place.group), place.gpu, place.compute_type, partition), place_(place),
      calls_(calls) {
    static_assert(kSlots <= kMostWaiting && kMostWords <= kWordsPerSlot);
    static_assert(sizeof(SharedMemory) <= Calls::kPageSize);
}

std::optional<OwnChannel::SharedWord> NvgpuOwnChannel::create() {
    page_ = calls_.allocate_page(place_.address_space);
    if (!page_) return std::nullopt;
    shared_ = new (page_->on_cpu) SharedMemory{};

    channel_ = calls_.create_channel(place_.run_list, place_.address_space);
    if (!channel_) return std::nullopt;
    // In a subcontext of its own, the channel cannot disturb the work of others.
    subcontext_ = calls_.create_subcontext(place_.group, place_.address_space);
    if (!subcontext_ || !calls_.add_channel(place_.group, *channel_, *subcontext_) ||
        !calls_.start_channel(*channel_, kRingEntries, place_.compute_type))
        return std::nullopt;
    return SharedWord{&shared_->finished, address_of(&shared_->finished)};
}

void NvgpuOwnChannel::remove(bool gpu_is_stuck) {
    if (gpu_is_stuck) {
        // The driver would have to remove the channel by force now. If that fails, it stops Vulkan's and
        // CUDA's channels too. So leave ours where it is. It goes away when the program ends.
        log_info("the GPU is busy, so Culkan's channel stays there");
        return;
    }
    if (subcontext_) {
        calls_.remove_channel(place_.group, *channel_);
        calls_.delete_subcontext(place_.group, *subcontext_);
    }
    if (channel_) calls_.close_channel(*channel_);
    if (page_) calls_.free_page(place_.address_space, *page_);
}

Submitted NvgpuOwnChannel::submit(const std::vector<uint32_t> &commands) {
    // Nobody has to wait for room here, because Vulkan's next submission is another occasion.
    if (waiting() == kSlots) return Submitted::NoRoom;

    uint32_t *slot = shared_->sends[next_slot_];
    std::ranges::copy(commands, slot);
    const Submitted submitted = calls_.submit(*channel_, address_of(slot), commands.size());
    if (submitted == Submitted::Yes) next_slot_ = (next_slot_ + 1) % kSlots;
    return submitted;
}

// The address at which the GPU finds a part of the shared memory.
uint64_t NvgpuOwnChannel::address_of(const void *part) const {
    return page_->on_gpu + static_cast<uint64_t>(static_cast<const char *>(part) -
                                                 static_cast<const char *>(page_->on_cpu));
}

} // namespace culkan::nvgpu

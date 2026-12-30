#include "drivers/rm/own_channel.h"

#include "core/log.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>

namespace culkan::rm {
namespace {

// ---- The memory that the channel shares with the GPU ----
//
// The GPU follows the ring up to its end, and writes down the number of the last send that it has finished.
// Every part starts on a page of its own, which is more than the GPU asks for.
constexpr size_t kPage       = 4096;
constexpr size_t kRing       = 0 * kPage;
constexpr size_t kControl    = 1 * kPage; // NVIDIA calls this USERD
constexpr size_t kFinished   = 2 * kPage;
constexpr size_t kCommands   = 3 * kPage; // one slot for each entry of the ring
constexpr size_t kMemorySize = 7 * kPage;

constexpr uint32_t kSlots       = 128;
constexpr size_t   kEndOfRing   = kControl + 0x8c; // NVIDIA calls this GP_PUT
constexpr size_t   kSizeOfEntry = 2 * sizeof(uint32_t);
constexpr size_t   kSizeOfSlot  = 32 * sizeof(uint32_t);
static_assert(kSlots * kSizeOfEntry <= kPage);
static_assert(kCommands + kSlots * kSizeOfSlot == kMemorySize);

// An entry of the ring has room for 40 bits of an address (GP_ENTRY1_GET_HI in clc56f.h). Address spaces are
// larger than that.
constexpr uint64_t kHighestAddress = (uint64_t{1} << 40) - 1;

// The doorbell is a register of the GPU. Writing the number of a channel there tells the GPU that
// the channel has something new.
constexpr size_t kDoorbellPage = 0x10000;
constexpr size_t kDoorbell     = 0x90; // NVC361_NOTIFY_CHANNEL_PENDING

constexpr uint32_t low(uint64_t value) { return static_cast<uint32_t>(value); }
constexpr uint32_t high(uint64_t value) { return static_cast<uint32_t>(value >> 32); }

std::string name_of(Handle group) {
    char name[12];
    std::snprintf(name, sizeof name, "0x%x", group);
    return name;
}

} // namespace

RmOwnChannel::RmOwnChannel(const Place &place, const Calls &calls, const Partition &partition)
    : OwnChannel(name_of(place.group), place.gpu, place.compute_type, partition), place_(place),
      calls_(calls) {
    static_assert(kSlots <= kMostWaiting && kMostWords * sizeof(uint32_t) <= kSizeOfSlot);
}

std::optional<OwnChannel::SharedWord> RmOwnChannel::create() {
    if (!place_.doorbell_type) {
        log_error("Vulkan's driver does not use a doorbell object, so its type is unknown");
        return std::nullopt;
    }
    const ClientId client = place_.client;
    const auto     keep   = [this](Handle object) {
        if (object) objects_.push_back(object);
        return object;
    };

    SystemMemoryParameters for_memory{};
    for_memory.owner           = client.handle;
    for_memory.attributes      = kCpuCachedMemory;
    for_memory.more_attributes = kNotGpuCached;
    for_memory.size            = kMemorySize;
    const Handle memory_object =
        keep(calls_.create(client, place_.device, kSystemMemory, for_memory, "allocate memory"));
    if (!memory_object) return std::nullopt;
    memory_ = static_cast<uint32_t *>(
        calls_.map_for_cpu(client, place_.device, memory_object, kMemorySize, 0, kRmPath));
    if (!memory_) return std::nullopt;
    std::memset(memory_, 0, kMemorySize);

    const AddressRangeParameters for_range{0, kHighestAddress, place_.address_space};
    const Handle range = keep(
        calls_.create(client, place_.device, kAddressRange, for_range, "reserve GPU addresses"));
    if (!range) return std::nullopt;
    address_ = calls_.map_on_gpu(client, place_.device, range, memory_object, kMemorySize);
    if (!address_) return std::nullopt;

    // In a subcontext of its own, the channel cannot disturb the work of others.
    const SubcontextParameters for_subcontext{place_.address_space, kAsyncSubcontext, 0};
    const Handle               subcontext = keep(calls_.create(
        client, place_.group, kSubcontext, for_subcontext, "create a subcontext for Culkan's channel"));
    if (!subcontext) return std::nullopt;

    ChannelParametersStart for_channel{};
    for_channel.ring         = address_ + kRing;
    for_channel.ring_entries = kSlots;
    for_channel.flags        = kAsyncCompute;
    for_channel.subcontext   = subcontext;
    const Handle channel = keep(calls_.create_channel(client, place_.group, place_.channel_type,
                                                      for_channel, memory_object, kControl));
    if (!channel) return std::nullopt;
    const std::optional<uint32_t> number = calls_.start_channel(client, channel);
    if (!number) return std::nullopt;
    doorbell_number_ = *number;

    // This one goes away with the channel.
    if (!calls_.create(client, channel, place_.compute_type, "create a compute object"))
        return std::nullopt;

    const Handle doorbell = keep(
        calls_.create(client, place_.subdevice, place_.doorbell_type, "create a doorbell object"));
    if (!doorbell) return std::nullopt;
    doorbell_page_ = static_cast<uint32_t *>(calls_.map_for_cpu(
        client, place_.subdevice, doorbell, kDoorbellPage, kMapForWriting, place_.gpu_file));
    if (!doorbell_page_) return std::nullopt;
    return SharedWord{memory(kFinished), address_ + kFinished};
}

// The driver can also remove a channel in which commands are still waiting.
void RmOwnChannel::remove(bool) {
    if (doorbell_page_) calls_.unmap(doorbell_page_, kDoorbellPage);
    if (memory_) calls_.unmap(memory_, kMemorySize);
    std::for_each(objects_.rbegin(), objects_.rend(),
                  [this](Handle object) { calls_.free(place_.client, object); });
}

Submitted RmOwnChannel::submit(const std::vector<uint32_t> &commands) {
    // One slot always stays empty, because a full ring would look like an empty one. If there is no other,
    // this waits, because it may take long until there is another occasion to send the setting.
    if (!wait_until_waiting(kSlots - 2)) return Submitted::NoRoom;

    const size_t start = kCommands + next_slot_ * kSizeOfSlot;
    std::ranges::copy(commands, memory(start));
    uint32_t *entry = memory(kRing + next_slot_ * kSizeOfEntry);
    entry[0]        = low(address_ + start);
    entry[1]        = high(address_ + start) | static_cast<uint32_t>(commands.size()) << 10;
    next_slot_      = (next_slot_ + 1) % kSlots;

    // The GPU must find the commands when it sees the new end of the ring, and the new end when it
    // hears the doorbell.
    std::atomic_ref(*memory(kEndOfRing)).store(next_slot_, std::memory_order_seq_cst);
    uint32_t &doorbell = doorbell_page_[kDoorbell / sizeof(uint32_t)];
    std::atomic_ref(doorbell).store(doorbell_number_, std::memory_order_release);
    return Submitted::Yes;
}

} // namespace culkan::rm

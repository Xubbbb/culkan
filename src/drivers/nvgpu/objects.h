// What CUDA and Vulkan have created so far.
//
// Everything they create is an open file, so things are found by the number of their file. After a
// file is closed, a new one can get the same number, but that is another thing then.
//
// Except for Objects::may_contain(), nothing in here is protected against other threads. The driver
// class takes care of that.
#pragma once

#include "core/sharing.h"
#include "drivers/nvgpu/own_channel.h"
#include "drivers/nvgpu/structures.h"
#include "platform/platform.h"

#include <array>
#include <atomic>
#include <map>
#include <memory>
#include <unordered_map>
#include <utility>
#include <variant>

namespace culkan::nvgpu {

// A switch buffer of Vulkan (see arch/chip.h). CUDA's address spaces need it, too.
class SwitchBuffer {
public:
    // It has 136 bytes for each of the 64 subcontexts, and the driver allocates whole pages.
    static constexpr size_t kSize = 0x3000;

    // Vulkan has mapped it like this. It may close the file that is in there, so this opens another one.
    SwitchBuffer(Platform &platform, const MapOnGpuArgs &as_vulkan_did)
        : mapping(as_vulkan_did), platform_(platform) {
        mapping.memory = platform.duplicate(as_vulkan_did.memory);
    }
    ~SwitchBuffer() {
        if (mapping.memory >= 0) platform_.close_device(mapping.memory);
    }
    SwitchBuffer(const SwitchBuffer &)            = delete;
    SwitchBuffer &operator=(const SwitchBuffer &) = delete;

    MapOnGpuArgs mapping;

private:
    Platform &platform_;
};

// CUDA and Vulkan make their calls through the same library, but each has a control file of its own.
// Whatever is created through that belongs to the same side.
struct ControlFile {
    bool of_vulkan = false; // It is Vulkan's if one of its channels gets a buffer for depth culling.

    // Vulkan has mapped this memory, which could be a switch buffer, and has not created a group since then.
    std::shared_ptr<SwitchBuffer> new_switch_buffer = nullptr;
};

struct AddressSpace {
    int                          file;
    std::shared_ptr<ControlFile> control;

    // In an address space of CUDA, the switch buffer that Culkan has mapped there.
    std::shared_ptr<SwitchBuffer> switch_buffer = nullptr;
};

// A channel group of Vulkan that has an async compute channel. Vulkan's driver creates several groups
// for one device, but only one of them has any. That is the one that CUDA can join and that gets a
// quota.
struct GraphicsContext {
    GraphicsContext(const NvgpuOwnChannel::Place &where, std::shared_ptr<SwitchBuffer> buffer,
                    const Calls &calls, const Partition &partition)
        : place(where), switch_buffer(std::move(buffer)), own_channel(where, calls, partition) {}

    const NvgpuOwnChannel::Place        place;
    const std::shared_ptr<SwitchBuffer> switch_buffer; // null if the program has no queue for async compute
    NvgpuOwnChannel                     own_channel;

    // After how many of Vulkan's next submissions Culkan repeats its setting.
    unsigned repeats = 0;
};

// A channel group of CUDA for the kernels of one of its contexts.
struct CudaGroup {
    CudaContext number; // for core/sharing.h

    // The graphics context that its channels go to, or null if the CUDA context runs on its own.
    std::shared_ptr<GraphicsContext> joined = nullptr;

    // The subcontexts for these channels in there. There is one for each address space of CUDA's.
    std::map<std::shared_ptr<AddressSpace>, uint32_t> subcontexts = {};
};

struct Group {
    int                           file;
    std::shared_ptr<ControlFile>  control;
    std::shared_ptr<SwitchBuffer> switch_buffer = nullptr; // Vulkan's driver has allocated it for this group.

    // The two kinds of groups that matter. For all others, both are null.
    std::shared_ptr<GraphicsContext> graphics = nullptr;
    std::shared_ptr<CudaGroup>       cuda     = nullptr;
};

struct Channel {
    std::shared_ptr<ControlFile>  control;
    int                           run_list;
    std::shared_ptr<AddressSpace> address_space = nullptr;

    // The group that the program has put it into. A channel of CUDA may really be in a graphics
    // context instead.
    std::shared_ptr<Group>           group       = nullptr;
    std::shared_ptr<GraphicsContext> joined      = nullptr;
    uint32_t                         subcontext  = 0; // where it really is
    unsigned                         submissions = 0; // so far

    bool is_async_compute() const { return subcontext != kGraphicsSubcontext; }

    // The graphics context that it is in, if any.
    std::shared_ptr<GraphicsContext> context() const {
        return joined ? joined : group ? group->graphics : nullptr;
    }
};

class Objects {
public:
    // Returns null if the file is not such a thing.
    template <typename T> std::shared_ptr<T> find(int file) const {
        const auto found = by_file_.find(file);
        if (found == by_file_.end()) return nullptr;
        const auto *object = std::get_if<std::shared_ptr<T>>(&found->second);
        return object ? *object : nullptr;
    }

    template <typename T> std::shared_ptr<T> add(int file, T object) {
        auto added     = std::make_shared<T>(std::move(object));
        by_file_[file] = added;
        if (has_flag(file)) is_in_use_[file] = true;
        return added;
    }

    void remove(int file) {
        by_file_.erase(file);
        if (has_flag(file)) is_in_use_[file] = false;
    }

    // Returns false if the file is certainly none of these. This is safe at any time, even while
    // another thread adds or removes something.
    bool may_contain(int file) const { return !has_flag(file) || is_in_use_[file]; }

    template <typename T, typename Condition> size_t count(Condition matches) const {
        size_t count = 0;
        for (const auto &[file, object] : by_file_) {
            const auto *found = std::get_if<std::shared_ptr<T>>(&object);
            if (found && matches(**found)) count++;
        }
        return count;
    }

private:
    using Object = std::variant<std::shared_ptr<ControlFile>, std::shared_ptr<AddressSpace>,
                                std::shared_ptr<Group>, std::shared_ptr<Channel>>;
    std::unordered_map<int, Object> by_file_;

    // For may_contain(). Usually a program cannot have more files open than this.
    static constexpr int                  kFlags = 1024;
    std::array<std::atomic<bool>, kFlags> is_in_use_{};
    static bool                           has_flag(int file) { return file >= 0 && file < kFlags; }
};

} // namespace culkan::nvgpu

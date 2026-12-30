#include "drivers/rm/address_spaces.h"

#include "core/log.h"

#include <algorithm>
#include <utility>

namespace culkan::rm {

void AddressSpaces::add(const UvmSpace &space) {
    std::lock_guard lock(mutex_);
    spaces_.push_back({space});
}

void AddressSpaces::remove(int uvm_file, const GpuUuid &gpu) {
    std::lock_guard lock(mutex_);
    const auto      space = std::ranges::find_if(spaces_, [&](const AddressSpace &candidate) {
        return candidate.uvm.file == uvm_file && candidate.uvm.gpu == gpu;
    });
    if (space == spaces_.end()) return;
    unmap_switch_buffer(*space);
    spaces_.erase(space);
}

void AddressSpaces::forget(int uvm_file) {
    std::lock_guard lock(mutex_);
    std::erase_if(spaces_, [&](const AddressSpace &space) { return space.uvm.file == uvm_file; });
}

bool AddressSpaces::map_switch_buffer(const GraphicsContext &graphics, const CudaGroup &cuda,
                                      Handle address_space) {
    const auto [memory, address] = *graphics.switch_buffer;

    std::lock_guard lock(mutex_);
    const auto      space = std::ranges::find_if(spaces_, [&](const AddressSpace &candidate) {
        return candidate.uvm.client.handle == cuda.client.handle &&
               candidate.uvm.handle == address_space;
    });
    if (space == spaces_.end()) {
        log_error("CUDA has not registered its address space, so it cannot use the switch buffer");
        return false;
    }
    if (space->switch_buffer_of == graphics.number) return true;
    unmap_switch_buffer(*space); // If there is one, it is of a context that Vulkan has closed.

    const Handle duplicate = calls_.duplicate(cuda.client, cuda.device, graphics.client.handle,
                                              memory, "give CUDA access to the switch buffer");
    if (!duplicate) return false;
    const bool mapped = reserve(*space, address) &&
                        calls_.map_for_cuda(space->uvm, duplicate, address, SwitchBuffer::kSize);
    calls_.free(cuda.client, duplicate); // The mapping keeps the memory alive.
    if (mapped) space->switch_buffer_of = graphics.number;
    return mapped;
}

// nvidia-uvm reserves addresses for all GPUs at once, and Vulkan's driver uses the same ones on each of
// them. So the first GPU that needs a switch buffer reserves its addresses, and the last one that has
// it gives them back.

bool AddressSpaces::reserve(AddressSpace &space, uint64_t address) {
    if (!is_reserved(space.uvm.file, address) &&
        !calls_.reserve_for_cuda(space.uvm.file, address, SwitchBuffer::kSize))
        return false;
    space.switch_buffer_address = address;
    return true;
}

void AddressSpaces::unmap_switch_buffer(AddressSpace &space) {
    space.switch_buffer_of = 0;
    const uint64_t address = std::exchange(space.switch_buffer_address, 0);
    if (address && !is_reserved(space.uvm.file, address))
        calls_.unmap_for_cuda(space.uvm.file, address, SwitchBuffer::kSize);
}

bool AddressSpaces::is_reserved(int uvm_file, uint64_t address) const {
    return std::ranges::any_of(spaces_, [&](const AddressSpace &space) {
        return space.uvm.file == uvm_file && space.switch_buffer_address == address;
    });
}

} // namespace culkan::rm

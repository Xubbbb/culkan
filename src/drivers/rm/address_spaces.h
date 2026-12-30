// CUDA's address spaces, and Vulkan's switch buffer in them.
//
// On some chips, the GPU saves some state in the switch buffer whenever it switches between
// subcontexts (see arch/chip.h). So a CUDA context that joins a graphics context needs this buffer
// too, at the same address as Vulkan. nvidia-uvm maps it, through the file that CUDA has opened for
// its address spaces.
#pragma once

#include "drivers/rm/calls.h"
#include "drivers/rm/objects.h"

#include <mutex>
#include <vector>

namespace culkan::rm {

class AddressSpaces {
public:
    explicit AddressSpaces(const Calls &calls) : calls_(calls) {}

    // CUDA has registered an address space with nvidia-uvm.
    void add(const UvmSpace &space);

    // CUDA is about to take its address space on a GPU back, because its last context there is gone.
    // The driver then drops the mapping of the switch buffer, but keeps the addresses reserved, and
    // the next CUDA context could not reserve them again. So this gives them back first.
    void remove(int uvm_file, const GpuUuid &gpu);

    // The program is about to close a file of nvidia-uvm, and its address spaces end with it.
    void forget(int uvm_file);

    // Maps the switch buffer of a graphics context for a CUDA context that is about to join it, unless
    // it is there already. That is so if another CUDA context has the same address space. Returns
    // false if this fails.
    bool map_switch_buffer(const GraphicsContext &graphics, const CudaGroup &cuda,
                           Handle address_space);

private:
    struct AddressSpace {
        UvmSpace uvm;

        // The address that is reserved for a switch buffer, and the number of the graphics context
        // whose buffer is mapped there. 0 if there is none.
        uint64_t switch_buffer_address = 0;
        uint64_t switch_buffer_of      = 0;
    };

    bool reserve(AddressSpace &space, uint64_t address);
    void unmap_switch_buffer(AddressSpace &space);
    bool is_reserved(int uvm_file, uint64_t address) const;

    const Calls &calls_;

    // Protects the list. It is also held during the calls to nvidia-uvm, so that two CUDA contexts that
    // start together do not map the same buffer twice.
    std::mutex                mutex_;
    std::vector<AddressSpace> spaces_;
};

} // namespace culkan::rm

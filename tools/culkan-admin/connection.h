// How culkan-admin reaches a GPU. Each of NVIDIA's kernel drivers has its own calls for that: rm.h is for
// desktop and server GPUs, and nvgpu.h is for Jetson. The registers themselves are the same.
#pragma once

#include "arch/chip.h"
#include "common/error.h"
#include "culkan-admin/system.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace culkan::admin {

// A register that is to be read, or to be changed if there are `changed_bits`.
struct Register {
    uint32_t address;
    uint32_t value        = 0;
    uint32_t changed_bits = 0;
};

class Connection {
public:
    virtual ~Connection() = default;

    struct Description {
        const Chip *chip;         // null if Culkan does not support it
        std::string address;      // such as "0000:01:00.0", or "igpu0" on a Jetson
        unsigned    gpcs;         // those that work
        unsigned    tpcs_per_gpc; // working or not
    };
    virtual Description describe() const = 0;

    // Reads or changes registers, in this order. On desktop GPUs, this is a single call, so nobody else can use the
    // driver in between. Throws if the driver refuses.
    virtual void access(std::vector<Register> &registers) const = 0;

    // The processes that use this GPU for graphics. On a Jetson, these can also be others that use it.
    virtual std::vector<int> processes() const = 0;
};

// Connects to a GPU. `which` is its address, or the number in /dev/nvidia<number>, or empty for the first one.
// Throws if there is no such GPU, or if the user is not root.
std::unique_ptr<Connection> connect(System &system, const std::string &which);

// ---- For the two connections ----

// Does what access() should do. The structures of both drivers have the same fields, but in another order.
// `call` passes a list of them to the driver, and gets a text for its error message.
template <typename Access, typename Call>
void access_with(std::vector<Register> &registers, Call call) {
    std::string         purpose = "read the GPU's registers";
    std::vector<Access> accesses(registers.size());
    for (size_t i = 0; i < registers.size(); i++) {
        const bool write         = registers[i].changed_bits != 0;
        accesses[i].operation    = write ? Access::kWrite : Access::kRead;
        accesses[i].address      = registers[i].address;
        accesses[i].value        = registers[i].value;
        accesses[i].changed_bits = registers[i].changed_bits;
        if (write) purpose = "change the GPU's registers";
    }
    call(accesses, purpose);
    for (size_t i = 0; i < registers.size(); i++) {
        if (accesses[i].status != 0) throw tool::Error("NVIDIA's driver refused to " + purpose);
        registers[i].value = accesses[i].value;
    }
}

} // namespace culkan::admin

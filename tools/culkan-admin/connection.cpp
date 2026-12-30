#include "culkan-admin/connection.h"

#include "culkan-admin/nvgpu.h"
#include "culkan-admin/rm.h"

namespace culkan::admin {

std::unique_ptr<Connection> connect(System &system, const std::string &which) {
    if (!system.is_root())
        throw tool::Error("only root may use the GPU's registers, so start culkan-admin with sudo");

    // A Jetson also has files of the other driver, but these are only for its display.
    const bool is_jetson = system.has(nvgpu::kControlPath);
    return is_jetson ? nvgpu::connect(system, which) : rm::connect(system, which);
}

} // namespace culkan::admin

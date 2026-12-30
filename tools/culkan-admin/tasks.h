// What culkan-admin does with a GPU.
#pragma once

#include "culkan-admin/command_line.h"
#include "culkan-admin/system.h"

#include <iosfwd>

namespace culkan::admin {

// Does what the user has asked for. Returns the exit status of the tool.
int run(const Options &options, System &system, std::ostream &out);

} // namespace culkan::admin

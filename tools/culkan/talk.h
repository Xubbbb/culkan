// Does what the user wants from a program that is already running.
#pragma once

#include "culkan/command_line.h"
#include "culkan/programs.h"

#include <string>

namespace culkan::tool {

// Sends the request to the program that the user means. Returns the status of the program after that, as
// text. `folder` is the one with the sockets.
std::string talk(const Talk &command, const std::string &folder, const Program::Ask &ask);

} // namespace culkan::tool

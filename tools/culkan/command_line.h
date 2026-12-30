// Reads the command line of the culkan tool.
#pragma once

#include "common/launch.h"
#include "common/words.h"

#include <optional>
#include <string>
#include <sys/types.h>
#include <vector>

namespace culkan::tool {

// "culkan run"
struct Run {
    Environment              settings; // the variables that docs/architecture.md describes
    std::vector<std::string> program;  // with its arguments
};

// Reads what follows "run". The first word that is not an option is the program.
Run parse_run(Words words);

// The commands for a program that is already running.
struct Talk {
    std::optional<pid_t> process; // if the user has named one
    std::string          request; // what to send to it, or nothing for "culkan status"
};

// Reads what follows "status", "set-quota", "set-mode" or "set-cap".
Talk parse_talk(const std::string &command, Words words);

} // namespace culkan::tool

// Reads the command line of culkan-admin.
#pragma once

#include "common/words.h"

#include <optional>
#include <string>

namespace culkan::admin {

struct Options {
    enum class Task { Verify, Isolate, Clear };

    Task               task;
    std::string        gpu; // as for connect()
    std::optional<int> seconds;
};

// Returns nothing if the user wants to read the help text.
std::optional<Options> parse(tool::Words words);

} // namespace culkan::admin

// How the tools report a problem.
#pragma once

#include <iostream>
#include <stdexcept>
#include <string>

namespace culkan::tool {

// Something the user has to know, as a sentence. The tool prints it and ends with this exit status.
struct Error : std::runtime_error {
    explicit Error(const std::string &sentence, int status = 1)
        : std::runtime_error(sentence), exit_status(status) {}

    int exit_status;
};

// The command line does not make sense.
struct UsageError : Error {
    explicit UsageError(const std::string &sentence) : Error(sentence + " (see --help)", 2) {}
};

// Runs the main part of a tool, and returns the exit status.
template <typename MainPart> int run_tool(const char *name, MainPart main_part) {
    try {
        return main_part();
    } catch (const std::exception &error) {
        std::cerr << name << ": " << error.what() << "\n";
        const auto *ours = dynamic_cast<const Error *>(&error);
        return ours ? ours->exit_status : 1;
    }
}

} // namespace culkan::tool

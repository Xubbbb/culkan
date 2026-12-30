// Starts programs, and collects what they print.
#pragma once

#include <map>
#include <string>
#include <sys/types.h>
#include <vector>

namespace test {

struct Finished {
    pid_t       process;
    int         exit_status; // -1 if a signal ended it
    int         signal;      // 0 if it ended by itself
    std::string output;      // what it wrote to stdout and stderr
};

using Variables = std::map<std::string, std::string>;

// Runs a program until it ends. It gets these environment variables in addition to ours.
Finished run(const std::vector<std::string> &command, const Variables &variables = {});

} // namespace test

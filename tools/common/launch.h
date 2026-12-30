// Starts a program with one of Culkan's libraries loaded into it.
#pragma once

#include <map>
#include <string>
#include <vector>

namespace culkan::tool {

// Environment variables and their values.
using Environment = std::map<std::string, std::string>;

// Finds one of Culkan's libraries next to this tool. After installation, that is in the lib folder beside
// the tool's bin folder. In the build tree it is where `in_build_tree` leads from the tool's folder.
std::string find_library(const std::string &name, const std::string &in_build_tree);

// The value for LD_PRELOAD that loads `library` before all others. `current` is the present value, or
// null.
std::string preload_first(const std::string &library, const char *current);

// Turns this process into the program, so that signals and the exit status are the program's own. The
// program also gets these variables.
[[noreturn]] void become(const std::vector<std::string> &program, const Environment &variables);

} // namespace culkan::tool

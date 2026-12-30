#include "common/launch.h"

#include "common/error.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <unistd.h>

namespace culkan::tool {

std::string find_library(const std::string &name, const std::string &in_build_tree) {
    const std::filesystem::path here = std::filesystem::read_symlink("/proc/self/exe").parent_path();
    for (const std::string &folder : {std::string(CULKAN_FROM_BIN_TO_LIB), in_build_tree}) {
        const std::filesystem::path library = (here / folder / name).lexically_normal();
        if (std::filesystem::exists(library)) return library;
    }
    throw Error("cannot find " + name + ", which should have been installed together with this tool");
}

std::string preload_first(const std::string &library, const char *current) {
    if (library.find_first_of(" :") != std::string::npos)
        throw Error("cannot load " + library + ", because its path contains a space or a colon");
    return current && *current ? library + ":" + current : library;
}

void become(const std::vector<std::string> &program, const Environment &variables) {
    for (const auto &[name, value] : variables) setenv(name.c_str(), value.c_str(), 1);

    std::vector<char *> arguments;
    for (const std::string &word : program) arguments.push_back(const_cast<char *>(word.c_str()));
    arguments.push_back(nullptr);
    execvp(arguments[0], arguments.data());

    // This is only reached if the program cannot be started. A shell returns the same exit status then.
    const int error = errno;
    throw Error("cannot start " + program[0] + ": " + std::strerror(error), error == ENOENT ? 127 : 126);
}

} // namespace culkan::tool

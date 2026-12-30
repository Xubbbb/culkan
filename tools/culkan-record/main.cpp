// The culkan-record tool: writes down the calls that a program makes into NVIDIA's kernel drivers.
#include "common/error.h"
#include "common/launch.h"
#include "common/words.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace culkan::tool;

namespace {

constexpr char kUsage[] =
    R"(culkan-record writes down the calls that a program makes into NVIDIA's kernel drivers. Culkan's tests
play such recordings back, so that they need no GPU.

  culkan-record -o FILE [--] PROGRAM [ARGUMENTS]

Run it without Culkan. FILE appears with the program's first call into a driver. If the program starts
others, only the first one that uses a driver is recorded.

FILE begins with the version of the driver and the command, so look at these lines before you share it.
It contains neither the id of the GPU nor the names of processes.
)";

// The library creates the recording, and it can only do that if the file does not exist. So this deletes
// an old one, after checking that a new one can be made.
void make_way_for(const std::filesystem::path &file) {
    if (std::filesystem::exists(file) && !std::filesystem::is_regular_file(file))
        throw Error(file.string() + " is not an ordinary file");
    if (!std::ofstream(file)) throw Error("cannot write " + file.string() + ": " + std::strerror(errno));
    std::filesystem::remove(file);
}

} // namespace

int main(int argc, char **argv) {
    return run_tool("culkan-record", [&] {
        Words                 words({argv + 1, argv + argc});
        bool                  help = words.left() == 0;
        std::filesystem::path file;
        while (words.next_is_option()) {
            const std::string option = words.take("an option");
            if (option == "--") break;
            if (option == "--help") help = true;
            else if (option == "-o") file = std::filesystem::absolute(words.take("the file after -o"));
            else throw UsageError("there is no option " + option);
        }
        if (help) {
            std::cout << kUsage;
            return 0;
        }
        if (file.empty()) throw UsageError("-o FILE is missing");
        if (words.left() == 0) throw UsageError("the program to start is missing");

        const std::string library = find_library("libculkan-record.so", ".");
        make_way_for(file);
        become(words.take_rest(), {{"CULKAN_RECORD_FILE", file},
                                   {"LD_PRELOAD", preload_first(library, std::getenv("LD_PRELOAD"))}});
    });
}

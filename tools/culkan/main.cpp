// The culkan tool: starts programs with Culkan, and talks to them while they run.
#include "common/error.h"
#include "common/launch.h"
#include "common/words.h"
#include "culkan/command_line.h"
#include "culkan/programs.h"
#include "culkan/talk.h"

#include <cstdlib>
#include <iostream>
#include <unistd.h>

using namespace culkan::tool;

namespace {

constexpr char kUsage[] =
    R"(culkan runs CUDA and Vulkan at the same time on one NVIDIA GPU.

  culkan run [OPTIONS] [--] PROGRAM [ARGUMENTS]   start a program with Culkan
      --quota TPCS     let CUDA use at most this many TPCs while the GPU also renders
      --cap always     let the quota count all the time
      --no-share       leave CUDA in a context of its own
      --log LEVEL      off, error (the default), info or debug

  culkan status [PID]                             show what Culkan does in a running program
  culkan set-quota [PID] TPCS                     change the quota
  culkan set-mode [PID] inter-sm|intra-sm         give CUDA TPCs of its own, or the same SMs as graphics
  culkan set-cap [PID] beside-graphics|always     choose when the quota counts

PID is the number of the program's process. It is only needed if several programs are running.

In intra-sm mode, neither side has a share that it can count on. No CUDA kernel must use more than 47 KiB of
shared memory per block there, or the program loses all its work on the GPU.
)";

std::string sockets() {
    const std::string folder = socket_folder(std::getenv("XDG_RUNTIME_DIR"), geteuid());
    make_private(folder);
    return folder;
}

[[noreturn]] void run(Words words) {
    Run run = parse_run(std::move(words));
    run.settings["LD_PRELOAD"] = preload_first(find_library("libculkan.so", "../../src/platform/linux"),
                                               std::getenv("LD_PRELOAD"));
    try {
        run.settings["CULKAN_SOCKET"] = sockets() + "/%p"; // Culkan replaces %p by the process number.
    } catch (const Error &error) {
        std::cerr << "culkan: the other commands will not find this program: " << error.what() << "\n";
    }
    become(run.program, run.settings);
}

} // namespace

int main(int argc, char **argv) {
    return run_tool("culkan", [&] {
        Words             words({argv + 1, argv + argc});
        const std::string command = words.left() > 0 ? words.take("a command") : "--help";
        if (command == "--help" || words.next_is("--help")) {
            std::cout << kUsage;
        } else if (command == "run") {
            run(words);
        } else if (command == "status" || command == "set-quota" || command == "set-mode" ||
                   command == "set-cap") {
            const Talk request = parse_talk(command, words);
            std::cout << talk(request, sockets(), culkan::ask);
        } else {
            throw UsageError("there is no command " + command);
        }
        return 0;
    });
}

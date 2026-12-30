// The culkan-admin tool: works with the GPU's own registers, which takes root.
#include "common/error.h"
#include "culkan-admin/command_line.h"
#include "culkan-admin/tasks.h"

#include <iostream>

using namespace culkan::admin;

namespace {

constexpr char kUsage[] =
    R"(culkan-admin checks how a GPU is split between CUDA and graphics, and can make the split strict.
It needs root. In a container, root also needs the capabilities SYS_ADMIN and SYS_PTRACE.

  culkan-admin verify [--gpu GPU] [--seconds S]     check that CUDA gets as many TPCs as its quota says
  culkan-admin isolate [--gpu GPU] [--seconds S]    keep graphics off the TPCs that CUDA gets
  culkan-admin isolate --clear [--gpu GPU]          undo this by hand, if the tool was killed or says so

Run it while the program is busy. GPU is the address that `culkan status` shows, such as 0000:01:00.0, or the
number in /dev/nvidia<number>. If you leave it out, this is the first GPU.
Without --seconds, verify takes 5 seconds, and isolate goes on until you press Ctrl+C.

The exit status of verify is 0 if CUDA got as many TPCs as its quota says, and 1 if not. That of isolate is 1
if graphics still has to stay off some TPCs in the end. The tool says why, and what to do then.

Strict isolation works for a single program with Culkan. Other programs can use the GPU as well.

On a Jetson, the GPU cannot go to sleep while this tool runs. And programs that start in the meantime could
get access to all registers of the GPU, so only use it if you trust them.
)";

} // namespace

int main(int argc, char **argv) {
    return culkan::tool::run_tool("culkan-admin", [&] {
        const std::optional<Options> options = parse(culkan::tool::Words({argv + 1, argv + argc}));
        if (!options) {
            std::cout << kUsage;
            return 0;
        }
        System system;
        return run(*options, system, std::cout);
    });
}

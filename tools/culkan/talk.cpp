#include "culkan/talk.h"

#include "culkan/report.h"

#include <algorithm>
#include <chrono>
#include <thread>

namespace culkan::tool {
namespace {

bool waits_for_gpu(const std::vector<Reply> &status) {
    return std::ranges::any_of(status, [](const Reply &gpu) {
        const auto partition = gpu.find("partition");
        return partition != gpu.end() && partition->second == "waiting";
    });
}

// The GPU carries out a change within a few milliseconds, if the program uses it. So this gives it a moment.
// Otherwise the user would see that the GPU has not confirmed the change yet, and think that something is wrong.
std::vector<Reply> status_after_change(const Program &program) {
    std::vector<Reply> status = program.status();
    for (int tries = 50; tries > 0 && waits_for_gpu(status); tries--) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        status = program.status();
    }
    return status;
}

} // namespace

std::string talk(const Talk &command, const std::string &folder, const Program::Ask &ask) {
    const Program program(folder, choose_process(folder, command.process), ask);
    const bool    changes = !command.request.empty();
    if (changes) program.send(command.request);

    std::string text = program.name() + "\n";
    for (const Reply &gpu : changes ? status_after_change(program) : program.status())
        text += "\n" + describe(gpu);
    return text;
}

} // namespace culkan::tool

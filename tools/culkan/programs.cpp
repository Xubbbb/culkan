#include "culkan/programs.h"

#include "common/error.h"
#include "ipc/address.h"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>

namespace culkan::tool {
namespace {

std::optional<pid_t> process_number(const std::string &name) {
    pid_t       number   = 0;
    const char *name_end = name.data() + name.size();
    const auto [end, error] = std::from_chars(name.data(), name_end, number);
    if (error != std::errc() || end != name_end || number <= 0) return std::nullopt;
    return number;
}

std::string command_name(pid_t process) {
    std::ifstream file("/proc/" + std::to_string(process) + "/comm");
    std::string   name;
    std::getline(file, name);
    return name.empty() ? "?" : name;
}

} // namespace

std::string socket_folder(const char *runtime_dir, uid_t user) {
    if (runtime_dir && *runtime_dir) return std::string(runtime_dir) + "/culkan";
    return "/tmp/culkan-" + std::to_string(user);
}

void make_private(const std::string &folder) {
    if (mkdir(folder.c_str(), 0700) != 0 && errno != EEXIST)
        throw Error("cannot make the folder " + folder + ": " + std::strerror(errno));

    struct stat info;
    const bool  ours = lstat(folder.c_str(), &info) == 0 && S_ISDIR(info.st_mode) && info.st_uid == geteuid();
    if (!ours || (info.st_mode & (S_IRWXG | S_IRWXO)) != 0)
        throw Error(folder + " is not a folder that only you can access");
}

std::vector<pid_t> find_processes(const std::string &folder) {
    std::vector<pid_t> processes;
    std::error_code    ignored; // Programs can end at any time, so a file may be gone when we look at it.
    for (const auto &entry : std::filesystem::directory_iterator(folder)) {
        const std::optional<pid_t> process = process_number(entry.path().filename());
        if (!process || !entry.is_socket(ignored)) continue;
        const auto address = socket_address(entry.path());
        if (address && is_abandoned(*address)) std::filesystem::remove(entry.path(), ignored);
        else processes.push_back(*process);
    }
    std::sort(processes.begin(), processes.end());
    return processes;
}

pid_t choose_process(const std::string &folder, std::optional<pid_t> wanted) {
    const std::vector<pid_t> running = find_processes(folder);
    if (wanted) {
        if (std::find(running.begin(), running.end(), *wanted) != running.end()) return *wanted;
        throw Error("process " + std::to_string(*wanted) +
                    " was not started with culkan run, does not use a GPU yet, or has ended");
    }
    if (running.empty()) throw Error("no program that was started with culkan run is using a GPU");
    if (running.size() == 1) return running[0];

    std::string sentence = "several programs are running, so add the number of the one you mean:";
    for (const pid_t process : running)
        sentence += "\n  " + std::to_string(process) + "  " + command_name(process);
    throw Error(sentence);
}

Program::Program(const std::string &folder, pid_t process, Ask ask)
    : socket_(folder + "/" + std::to_string(process)), process_(process), ask_(std::move(ask)) {}

std::string Program::name() const {
    return command_name(process_) + " (process " + std::to_string(process_) + ")";
}

Reply Program::send(const std::string &request) const {
    const std::optional<Reply> reply = ask_(socket_, request);
    if (!reply) throw Error(name() + " does not answer");
    const auto error = reply->find("error");
    if (error != reply->end()) throw Error(error->second);
    return *reply;
}

std::vector<Reply> Program::status() const {
    std::vector<Reply> gpus = {send("status 0")};
    while (true) {
        const std::optional<Reply> next = ask_(socket_, "status " + std::to_string(gpus.size()));
        if (!next || next->count("error")) return gpus; // There are no more GPUs.
        gpus.push_back(*next);
    }
}

} // namespace culkan::tool

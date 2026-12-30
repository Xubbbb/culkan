// The programs that run with Culkan, and how to reach them.
//
// Each of them listens at a control socket. The sockets are in a folder that only the user can access,
// and are named after the number of the process.
#pragma once

#include "ipc/client.h"

#include <functional>
#include <optional>
#include <string>
#include <sys/types.h>
#include <vector>

namespace culkan::tool {

// The folder is $XDG_RUNTIME_DIR/culkan, or /tmp/culkan-<user> if that variable is not set.
std::string socket_folder(const char *runtime_dir, uid_t user);

// Makes the folder if it is not there yet. Throws if other users can access it, because one of them could
// pose as a program then.
void make_private(const std::string &folder);

// The processes that listen at a socket in the folder. Sockets that others have left behind are deleted.
std::vector<pid_t> find_processes(const std::string &folder);

// Finds the process that the user means: the one they asked for, or else the only one there is.
pid_t choose_process(const std::string &folder, std::optional<pid_t> wanted);

class Program {
public:
    // Sends a request to a socket and returns the answer. This is culkan::ask(), except in tests.
    using Ask = std::function<std::optional<Reply>(const std::string &socket, const std::string &request)>;

    Program(const std::string &folder, pid_t process, Ask ask);

    std::string name() const; // such as "python3 (process 4711)"

    // Throws if the program does not answer, or if it answers with an error.
    Reply send(const std::string &request) const;

    // What the program says about each GPU that it uses. If it uses none yet, this has one entry that
    // says what is switched on.
    std::vector<Reply> status() const;

private:
    std::string socket_;
    pid_t       process_;
    Ask         ask_;
};

} // namespace culkan::tool

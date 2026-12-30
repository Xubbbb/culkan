#include "run_program.h"

#include <cstdlib>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>

namespace test {

Finished run(const std::vector<std::string> &command, const Variables &variables) {
    int pipe_ends[2];
    if (pipe(pipe_ends) != 0) throw std::runtime_error("no pipe");

    const pid_t process = fork();
    if (process == 0) {
        dup2(pipe_ends[1], STDOUT_FILENO);
        dup2(pipe_ends[1], STDERR_FILENO);
        ::close(pipe_ends[0]);
        ::close(pipe_ends[1]);
        // If the address sanitizer is in use, it is also in the libraries that are preloaded.
        setenv("ASAN_OPTIONS", "verify_asan_link_order=0", 1);
        for (const auto &[name, value] : variables) setenv(name.c_str(), value.c_str(), 1);
        std::vector<char *> arguments;
        for (const std::string &word : command) arguments.push_back(const_cast<char *>(word.c_str()));
        arguments.push_back(nullptr);
        execvp(arguments[0], arguments.data());
        _exit(127);
    }

    ::close(pipe_ends[1]);
    std::string output;
    char        part[4096];
    for (ssize_t n; (n = read(pipe_ends[0], part, sizeof part)) > 0;)
        output.append(part, static_cast<size_t>(n));
    ::close(pipe_ends[0]);

    int status = 0;
    waitpid(process, &status, 0);
    return {process, WIFEXITED(status) ? WEXITSTATUS(status) : -1, WIFSIGNALED(status) ? WTERMSIG(status) : 0,
            output};
}

} // namespace test

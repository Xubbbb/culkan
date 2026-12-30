#include "platform/linux/hooks.h"

#include "core/inside.h"
#include "core/session.h"
#include "ipc/server.h"
#include "platform/linux/caller.h"
#include "platform/linux/ending_threads.h"
#include "platform/linux/original.h"
#include "platform/linux/path_of_file.h"

#include <atomic>
#include <cerrno>
#include <cstdarg>
#include <unistd.h>

namespace culkan {
namespace {

// The process that the hooks work for, or 0 while Culkan has not started.
constinit std::atomic<pid_t> g_process = 0;

// Has nobody opened the control socket yet?
constinit std::atomic<bool> g_needs_socket = false;

// Should the backend see a call that is being made now? There are three cases in which it must not:
//
//   - Culkan has not started yet. Other libraries already make calls while they load.
//   - The call comes from inside Culkan. Either Culkan itself makes it, or a signal handler has
//     interrupted a thread there, which may hold a lock.
//   - This is a child process that uses our memory until it starts another program (vfork()). Python
//     closes all files in such a child, for example. They stay open for us, so the backend must not
//     think that they are gone.
bool is_for_backend() { return !t_inside_culkan && g_process == getpid(); }

// Lives while the backend works on a call.
class Visit {
public:
    ~Visit() { errno = errno_for_caller; }

    int errno_for_caller = errno; // Only a call that fails may change it.

private:
    const InsideCulkan inside_;
};

// Opens the control socket after the call that made the program use a GPU, if the user wants a socket. So a
// program that does not use a GPU does not get one.
void open_socket_if_needed(Session &current) {
    if (current.config.socket.empty() || !g_needs_socket || !current.uses_gpu()) return;
    if (g_needs_socket.exchange(false)) start_server(current, current.config.socket);
}

// Passes a call to the backend, and returns its answer.
[[gnu::noinline]] int pass_to_backend(const void *call_site, int file, unsigned long request,
                                      void *arguments) {
    Visit        visit;
    Session     &current = session(); // This starts a new one if it is the first call of a forked child.
    const Caller caller  = caller_at(call_site);
    if (caller == Caller::Other && current.config.log >= LogLevel::Info) {
        PathBuffer path;
        mention_caller(library_at(call_site), path_of(file, path));
    }

    const int result = current.driver()->on_call({caller, file, request, arguments});
    if (result == -1) visit.errno_for_caller = errno;
    open_socket_if_needed(current);
    return result;
}

[[gnu::noinline]] void tell_backend_of_close(int file) {
    const Visit visit;
    session().driver()->on_close(file);
}

} // namespace

void start_hooks() {
    g_needs_socket = true;
    g_process      = getpid();
}

} // namespace culkan

using namespace culkan;

// The hooks have no objects with a destructor, and what has them is not inlined. ending_threads.h says why.

extern "C" [[gnu::visibility("default")]] int ioctl(int file, unsigned long request, ...) {
    va_list rest;
    va_start(rest, request);
    void *arguments = va_arg(rest, void *);
    va_end(rest);
    if (!is_for_backend()) return original_ioctl(file, request, arguments);

    const Cancellation before = forbid_cancellation();
    const int          result = pass_to_backend(__builtin_return_address(0), file, request, arguments);
    restore_cancellation(before);
    return result;
}

extern "C" [[gnu::visibility("default")]] int close(int file) {
    // Without a session, there is no backend that could know the file.
    if (is_for_backend() && session_exists()) {
        const Cancellation before = forbid_cancellation();
        tell_backend_of_close(file);
        restore_cancellation(before);
    }
    return original_close(file);
}

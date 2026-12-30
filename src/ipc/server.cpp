#include "ipc/server.h"

#include "core/log.h"
#include "ipc/address.h"
#include "ipc/requests.h"

#include <atomic>
#include <cerrno>
#include <climits>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <poll.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>

namespace culkan {
namespace {

// How long a client can take to send its request. One that plays by the rules has sent it by the time we
// look, and the next one has to wait for us.
constexpr int kPatienceMs = 200;

// Linux gives each socket a number that no other one ever gets. Returns 0 if this is not a socket.
uint64_t cookie_of(int socket) {
    uint64_t  cookie = 0;
    socklen_t size   = sizeof cookie;
    getsockopt(socket, SOL_SOCKET, SO_COOKIE, &cookie, &size);
    return cookie;
}

struct Server {
    Session          &session;
    const int         socket;
    const uint64_t    cookie;  // of the socket
    const std::string path;    // of the socket's file
    const dev_t       device;  // This and the next tell our file from another one at the same path.
    const ino_t       inode;
    const pid_t       process; // that opened the socket

    // Some programs close all files that they do not know. The number of our socket may then belong to one
    // of their own, so this has to be asked before each use.
    bool has_its_socket() const { return cookie_of(socket) == cookie; }
};

// The server of this process. It is never freed, because its thread runs until the process is gone.
constinit std::atomic<Server *> g_server = nullptr;

// ---- Answering ----

// Only the user who runs the program may talk to it, and root.
bool may_connect(int client) {
    ucred     peer = {};
    socklen_t size = sizeof peer;
    return getsockopt(client, SOL_SOCKET, SO_PEERCRED, &peer, &size) == 0 &&
           (peer.uid == geteuid() || peer.uid == 0);
}

// Reads one request and sends the reply. A client that breaks the rules cannot keep us here for long.
void serve(Session &session, int client) {
    pollfd incoming = {.fd = client, .events = POLLIN, .revents = 0};
    if (!may_connect(client) || poll(&incoming, 1, kPatienceMs) != 1) return;

    // MSG_TRUNC makes recv() return the full length of a request, even if it does not fit. No request that
    // makes sense is so long, so it counts as an empty one.
    char          text[128];
    const ssize_t length = recv(client, text, sizeof text, MSG_DONTWAIT | MSG_TRUNC);
    if (length <= 0) return;
    std::string_view request(text, static_cast<size_t>(length));
    if (request.size() > sizeof text) request = {};

    const std::string reply = answer(session, request);
    send(client, reply.data(), reply.size(), MSG_DONTWAIT | MSG_NOSIGNAL); // It may have left by now.
}

void *run(void *argument) {
    const Server &server = *static_cast<const Server *>(argument);
    while (server.has_its_socket()) {
        const int client = accept4(server.socket, nullptr, nullptr, SOCK_CLOEXEC);
        if (client >= 0) {
            serve(server.session, client);
            close(client);
        } else {
            poll(nullptr, 0, 100); // The program has too many open files, for example. Try again later.
        }
    }
    return nullptr;
}

// The program must not notice the thread, so the thread leaves all signals to the program's own ones.
int start_thread(Server &server) {
    sigset_t all, before;
    sigfillset(&all);
    pthread_sigmask(SIG_SETMASK, &all, &before); // The new thread inherits this.
    pthread_t thread;
    const int error = pthread_create(&thread, nullptr, run, &server);
    pthread_sigmask(SIG_SETMASK, &before, nullptr);
    if (error) return error;
    pthread_setname_np(thread, "culkan");
    pthread_detach(thread);
    return 0;
}

// ---- The socket and its file ----

// Returns -1 if that fails, and errno says why.
int open_socket(const sockaddr_un &address) {
    const int server = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (server < 0) return -1;
    // bind() creates the file with the permissions of the socket, so there is no moment at which other
    // users could connect.
    if (fchmod(server, S_IRUSR | S_IWUSR) == 0 &&
        bind(server, reinterpret_cast<const sockaddr *>(&address), sizeof address) == 0 &&
        listen(server, SOMAXCONN) == 0)
        return server;
    const int error = errno;
    close(server);
    errno = error;
    return -1;
}

void remove_file_at_exit() {
    const Server *server = g_server;
    struct stat   file;
    if (server && server->process == getpid() && lstat(server->path.c_str(), &file) == 0 &&
        file.st_dev == server->device && file.st_ino == server->inode)
        unlink(server->path.c_str());
}

// A forked child has a copy of the socket, but no thread that answers. If its parent dies, clients would
// wait for an answer from the child, so it closes the copy.
void close_in_child() {
    const Server *server = g_server;
    if (server && server->has_its_socket()) close(server->socket);
}

std::string with_process_number(std::string path) {
    const std::string number = std::to_string(getpid());
    for (size_t at; (at = path.find("%p")) != std::string::npos;) path.replace(at, 2, number);
    return path;
}

// The program may be in another directory when it exits.
std::string full_path(const std::string &path) {
    char directory[PATH_MAX];
    if (path.starts_with('/') || !getcwd(directory, sizeof directory)) return path;
    return std::string(directory) + "/" + path;
}

} // namespace

void start_server(Session &session, const std::string &path) {
    const std::string file    = with_process_number(path);
    const auto        address = socket_address(file);
    if (!address) {
        log_error("cannot open the control socket %s, because its path is too long", file.c_str());
        return;
    }
    if (is_abandoned(*address)) unlink(address->sun_path);
    const int socket = open_socket(*address);
    if (socket < 0) {
        log_error("cannot open the control socket %s: %s", file.c_str(), std::strerror(errno));
        return;
    }

    struct stat made = {};
    lstat(file.c_str(), &made);
    auto *server = new Server{.session = session,
                              .socket  = socket,
                              .cookie  = cookie_of(socket),
                              .path    = full_path(file),
                              .device  = made.st_dev,
                              .inode   = made.st_ino,
                              .process = getpid()};
    if (const int error = start_thread(*server)) {
        log_error("cannot start the thread for the control socket: %s", std::strerror(error));
        unlink(file.c_str());
        close(socket);
        delete server;
        return;
    }
    g_server = server;
    std::atexit(remove_file_at_exit);
    pthread_atfork(nullptr, nullptr, close_in_child);
    log_info("listening on the control socket %s", server->path.c_str());
}

} // namespace culkan

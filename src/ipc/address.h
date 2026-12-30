// The address of the control socket. Both ends need it.
#pragma once

#include <cerrno>
#include <optional>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace culkan {

// Returns nothing if there can be no socket at this path. Unix sockets only allow about 100 characters.
inline std::optional<sockaddr_un> socket_address(const std::string &path) {
    sockaddr_un address = {};
    address.sun_family  = AF_UNIX;
    if (path.empty() || path.size() >= sizeof address.sun_path) return std::nullopt;
    path.copy(address.sun_path, path.size());
    return address;
}

inline int connect_to(int socket, const sockaddr_un &address) {
    return connect(socket, reinterpret_cast<const sockaddr *>(&address), sizeof address);
}

// Is this the socket of a program that is gone? One that was killed leaves the file behind.
inline bool is_abandoned(const sockaddr_un &address) {
    struct stat file;
    if (lstat(address.sun_path, &file) != 0 || !S_ISSOCK(file.st_mode)) return false;

    // The control socket has another type, so this never connects, and a program that listens does not
    // notice it. The connection is only "refused" if nobody has the socket open.
    const int  probe  = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    const bool nobody = connect_to(probe, address) != 0 && errno == ECONNREFUSED;
    close(probe);
    return nobody;
}

} // namespace culkan

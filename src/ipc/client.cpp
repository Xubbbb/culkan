#include "ipc/client.h"

#include "ipc/address.h"

#include <algorithm>
#include <sys/time.h>
#include <unistd.h>

namespace culkan {

std::optional<Reply> ask(const std::string &path, const std::string &request) {
    const auto address = socket_address(path);
    if (!address) return std::nullopt;
    const int program = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (program < 0) return std::nullopt;

    // The program may hang, or be stopped in a debugger. These limits also apply to connect().
    const timeval patience = {.tv_sec = 5, .tv_usec = 0};
    setsockopt(program, SOL_SOCKET, SO_SNDTIMEO, &patience, sizeof patience);
    setsockopt(program, SOL_SOCKET, SO_RCVTIMEO, &patience, sizeof patience);

    char    text[4096];
    ssize_t length = -1;
    if (connect_to(program, *address) == 0 &&
        send(program, request.data(), request.size(), MSG_NOSIGNAL) >= 0)
        length = recv(program, text, sizeof text, 0);
    close(program);
    if (length <= 0) return std::nullopt;
    return read_reply({text, static_cast<size_t>(length)});
}

Reply read_reply(std::string_view text) {
    Reply reply;
    while (!text.empty()) {
        const std::string_view line   = text.substr(0, text.find('\n'));
        const size_t           equals = line.find('=');
        if (equals != std::string_view::npos) reply.emplace(line.substr(0, equals), line.substr(equals + 1));
        text.remove_prefix(std::min(line.size() + 1, text.size()));
    }
    return reply;
}

} // namespace culkan

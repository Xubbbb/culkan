// The tool's end of the control socket.
#pragma once

#include <map>
#include <optional>
#include <string>
#include <string_view>

namespace culkan {

// What a program answered. An error has one entry, "error", with a sentence that explains it.
using Reply = std::map<std::string, std::string>;

// Sends one request, such as "status 0", "quota 20", "mode inter-sm" or "cap always", to the program
// that listens at `path`. Returns nothing if nobody answers there. requests.h lists all requests and
// their replies.
std::optional<Reply> ask(const std::string &path, const std::string &request);

// Takes the text of a reply apart.
Reply read_reply(std::string_view text);

} // namespace culkan

#include "ipc/requests.h"

#include "core/session.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <optional>

namespace culkan {
namespace {

// The words for the enums in culkan.h, in the same order.
constexpr std::array<std::string_view, 4> kStates = {"off", "waiting", "active", "inactive"};
constexpr std::array<std::string_view, 2> kModes  = {"intra-sm", "inter-sm"};
constexpr std::array<std::string_view, 2> kCaps   = {"beside-graphics", "always"};

template <typename Enum, size_t size>
std::optional<Enum> find_word(const std::array<std::string_view, size> &words, std::string_view word) {
    const auto found = std::find(words.begin(), words.end(), word);
    if (found == words.end()) return std::nullopt;
    return static_cast<Enum>(found - words.begin());
}

std::optional<unsigned> find_number(std::string_view text) {
    unsigned   number       = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), number);
    if (error != std::errc() || end != text.data() + text.size()) return std::nullopt;
    return number;
}

std::string line(std::string_view name, std::string_view value) {
    return std::string(name) + "=" + std::string(value) + "\n";
}

std::string describe(const culkan_status_t &status) {
    return line("chip", status.chip) +
           line("address", status.address) +
           line("tpcs", std::to_string(status.tpcs)) +
           line("gpcs", std::to_string(status.gpcs)) +
           line("sharing", kStates[status.sharing]) +
           line("sharing_reason", culkan_explain(status.sharing_reason)) +
           line("channels", std::to_string(status.channels)) +
           line("partition", kStates[status.partition]) +
           line("partition_reason", culkan_explain(status.partition_reason)) +
           line("mode", kModes[status.mode]) +
           line("quota", std::to_string(status.quota)) +
           line("cap", kCaps[status.cap]);
}

} // namespace

std::string answer(Session &session, std::string_view request) {
    if (request.ends_with('\n')) request.remove_suffix(1); // echo adds one, for example
    const size_t           space  = std::min(request.find(' '), request.size());
    const std::string_view name   = request.substr(0, space);
    const std::string_view value  = request.substr(std::min(space + 1, request.size()));
    const auto             number = find_number(value);

    if (name == "status" && number) {
        culkan_status_t status;
        if (session.status(*number, &status) == 0) return describe(status);
        return line("error", "The program does not use a GPU with this number.");
    }
    if (name == "quota" && number) return line("quota", std::to_string(session.set_quota(*number)));
    if (name == "balanced" && number) {
        const int quota = session.balanced_quota(*number);
        if (quota > 0) return line("balanced", std::to_string(quota));
        return line("error", "The program does not use a GPU yet.");
    }
    if (const auto mode = find_word<culkan_mode_t>(kModes, value); name == "mode" && mode) {
        session.set_mode(*mode);
        return line("mode", value);
    }
    if (const auto cap = find_word<culkan_cap_t>(kCaps, value); name == "cap" && cap) {
        session.set_cap(*cap);
        return line("cap", value);
    }
    return line("error", "This is not a request that Culkan knows. It knows: status N, quota N, balanced N, "
                         "mode intra-sm, mode inter-sm, cap beside-graphics and cap always.");
}

} // namespace culkan

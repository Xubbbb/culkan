#include "core/config.h"

#include <charconv>
#include <string_view>

namespace culkan {
namespace {

std::optional<unsigned> parse_tpcs(std::string_view text) {
    unsigned   tpcs = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), tpcs);
    if (error != std::errc() || end != text.data() + text.size() || tpcs == 0) return std::nullopt;
    return tpcs;
}

} // namespace

Config read_config(const std::function<const char *(const char *name)> &get) {
    Config config;

    const auto value_of = [&](const char *name) {
        const char *value = get(name);
        return std::string_view(value ? value : "");
    };
    const auto not_understood = [&](const char *name, const char *expected) {
        config.problems.push_back(std::string(name) + "=" + get(name) + " is ignored; use " + expected);
    };

    const std::string_view share = value_of("CULKAN_SHARE");
    if (share == "0") config.share = false;
    else if (!share.empty() && share != "1") not_understood("CULKAN_SHARE", "1 or 0");

    const std::string_view quota = value_of("CULKAN_QUOTA");
    if (!quota.empty() && quota != "off") {
        config.quota = parse_tpcs(quota);
        if (!config.quota) not_understood("CULKAN_QUOTA", "a number of TPCs, or off");
    }

    const std::string_view cap = value_of("CULKAN_CAP");
    if (cap == "always") config.cap = CULKAN_CAP_ALWAYS;
    else if (!cap.empty() && cap != "beside-graphics")
        not_understood("CULKAN_CAP", "beside-graphics or always");

    const std::string_view log = value_of("CULKAN_LOG");
    if (log == "off") config.log = LogLevel::Off;
    else if (log == "info") config.log = LogLevel::Info;
    else if (log == "debug") config.log = LogLevel::Debug;
    else if (!log.empty() && log != "error") not_understood("CULKAN_LOG", "off, error, info or debug");

    config.socket = value_of("CULKAN_SOCKET");
    return config;
}

} // namespace culkan

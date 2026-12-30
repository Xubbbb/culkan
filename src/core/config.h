// The settings a user gives Culkan through environment variables.
#pragma once

#include "core/log.h"
#include "culkan/culkan.h"

#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace culkan {

struct Config {
    bool                    share = true;            // CULKAN_SHARE: 1 or 0
    std::optional<unsigned> quota;                   // CULKAN_QUOTA: a number of TPCs, or off
    culkan_cap_t            cap = CULKAN_CAP_BESIDE_GRAPHICS; // CULKAN_CAP: beside-graphics or always
    std::string             socket;                  // CULKAN_SOCKET: a path, for the culkan tool
    LogLevel                log = LogLevel::Error;   // CULKAN_LOG: off, error, info or debug

    // One message for each variable that has a value we do not understand. It keeps its default.
    std::vector<std::string> problems;
};

// Reads the settings. `get` looks up a variable and returns null if it is not set, like getenv().
Config read_config(const std::function<const char *(const char *name)> &get);

} // namespace culkan

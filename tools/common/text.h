// What the tools need for the texts that they print.
#pragma once

#include <string>

namespace culkan::tool {

// Such as "1 TPC" or "8 TPCs".
inline std::string number_of(const std::string &thing, unsigned number) {
    return std::to_string(number) + " " + thing + (number == 1 ? "" : "s");
}

} // namespace culkan::tool

// Log lines go to stderr. CULKAN_LOG selects how many: off, error (the default), info or debug.
#pragma once

namespace culkan {

enum class LogLevel { Off, Error, Info, Debug };

void set_log_level(LogLevel level);

// An error is something that keeps Culkan from doing what the user asked for. Everything that is
// normal in a working run is info or debug.
[[gnu::format(printf, 1, 2)]] void log_error(const char *format, ...);
[[gnu::format(printf, 1, 2)]] void log_info(const char *format, ...);
[[gnu::format(printf, 1, 2)]] void log_debug(const char *format, ...);

} // namespace culkan

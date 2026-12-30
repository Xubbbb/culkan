#include "core/log.h"

#include <atomic>
#include <cerrno>
#include <cstdarg>
#include <cstdio>

namespace culkan {
namespace {

std::atomic<LogLevel> g_level{LogLevel::Error};

void write_line(LogLevel level, const char *format, va_list args) {
    if (level > g_level) return;
    const int caller_errno = errno; // We run inside other libraries' calls, which may look at it.
    char text[512];
    std::vsnprintf(text, sizeof text, format, args);
    std::fprintf(stderr, "culkan: %s\n", text);
    errno = caller_errno;
}

} // namespace

void set_log_level(LogLevel level) { g_level = level; }

void log_error(const char *format, ...) {
    va_list args;
    va_start(args, format);
    write_line(LogLevel::Error, format, args);
    va_end(args);
}

void log_info(const char *format, ...) {
    va_list args;
    va_start(args, format);
    write_line(LogLevel::Info, format, args);
    va_end(args);
}

void log_debug(const char *format, ...) {
    va_list args;
    va_start(args, format);
    write_line(LogLevel::Debug, format, args);
    va_end(args);
}

} // namespace culkan

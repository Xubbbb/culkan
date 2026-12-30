// Catches what Culkan writes to the log, which goes to stderr.
#pragma once

#include "core/log.h"
#include "test.h"

#include <cstdio>
#include <string>
#include <unistd.h>

namespace test {

class LogCapture {
public:
    explicit LogCapture(culkan::LogLevel level) {
        std::fflush(stderr);
        dup2(fileno(file_), STDERR_FILENO);
        culkan::set_log_level(level);
    }
    ~LogCapture() {
        culkan::set_log_level(culkan::LogLevel::Off);
        dup2(stderr_, STDERR_FILENO);
        close(stderr_);
        std::fclose(file_);
    }
    LogCapture(const LogCapture &)            = delete;
    LogCapture &operator=(const LogCapture &) = delete;

    std::string text() const {
        std::string text;
        std::rewind(file_);
        for (int c; (c = std::fgetc(file_)) != EOF;) text += static_cast<char>(c);
        return text;
    }
    bool contains(const std::string &words) const { return test::contains(text(), words); }

private:
    std::FILE *file_   = std::tmpfile();
    int        stderr_ = dup(STDERR_FILENO);
};

} // namespace test

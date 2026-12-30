// A new, empty folder for a test.
#pragma once

#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace test {

// It is deleted at the end, with everything in it.
class TemporaryFolder {
public:
    TemporaryFolder() {
        if (!mkdtemp(path_.data())) throw std::runtime_error("cannot make a temporary folder");
    }
    ~TemporaryFolder() {
        if (getpid() == creator_) std::filesystem::remove_all(path_); // A forked child leaves it alone.
    }
    TemporaryFolder(const TemporaryFolder &)            = delete;
    TemporaryFolder &operator=(const TemporaryFolder &) = delete;

    const std::string &path() const { return path_; }
    std::string        file(const std::string &name) const { return path_ + "/" + name; }

private:
    std::string path_    = std::filesystem::temp_directory_path() / "culkan-test-XXXXXX";
    const pid_t creator_ = getpid();
};

} // namespace test

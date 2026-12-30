// Writes down driver calls, in the format that tests/recording.h describes.
#pragma once

#include "core/driver.h"
#include "culkan-record/calls.h"

#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace culkan::record {

// The comments at the start of a recording. `home` is the user's home folder, which is left out of the
// command because it contains their name.
std::string heading(const std::string &driver_version, const std::vector<std::string> &command,
                    const std::string &home);

struct Call {
    Caller        caller;
    int           file;
    std::string   path; // of the file
    unsigned long request;
    void         *arguments;
};

// Several threads can use a recorder at the same time. The order of the calls in the recording is the
// order in which they ended.
class Recorder {
public:
    // `append` adds text to the recording.
    explicit Recorder(std::function<void(const std::string &)> append) : append_(std::move(append)) {}

    // Makes a call with `kernel`, writes it down, and returns what the kernel returned. The caller also finds
    // the kernel's errno.
    int call(const Call &call, const std::function<int()> &kernel);

    // A file is about to be closed.
    void close(int file, const std::string &path);

private:
    // These need the lock.
    std::string introduce(int file, const std::string &path);
    void        hide_ids(std::vector<Memory> &memory);

    const std::function<void(const std::string &)> append_;

    std::mutex                        mutex_; // protects everything below
    std::map<int, std::string>        files_; // those that the recording knows, and their paths
    std::vector<std::vector<uint8_t>> ids_;   // the numbers that identify a GPU, as far as they have appeared
};

} // namespace culkan::record

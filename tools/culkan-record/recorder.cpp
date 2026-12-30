#include "culkan-record/recorder.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <span>

namespace culkan::record {
namespace {

std::string hex(const std::vector<uint8_t> &bytes) {
    constexpr char kDigits[] = "0123456789abcdef";
    std::string    text;
    for (const uint8_t byte : bytes) {
        text += kDigits[byte >> 4];
        text += kDigits[byte & 15];
    }
    return text;
}

// Such as "  in@16 00ff\n".
std::string memory_line(const char *when, const Memory &memory) {
    std::string line = std::string("  ") + when;
    if (memory.pointer_at >= 0) line += "@" + std::to_string(memory.pointer_at);
    return line + " " + hex(memory.bytes) + "\n";
}

const char *name_of(Caller caller) {
    switch (caller) {
    case Caller::Cuda: return "cuda";
    case Caller::Graphics: return "graphics";
    case Caller::Other: break;
    }
    return "other";
}

std::string call_line(const Call &call, int result, int error) {
    char request[24];
    std::snprintf(request, sizeof request, "%lx", call.request);
    return std::string("call ") + name_of(call.caller) + " " + std::to_string(call.file) + " " + request +
           " " + std::to_string(result) + " " + std::to_string(result < 0 ? error : 0) + "\n";
}

} // namespace

std::string heading(const std::string &driver_version, const std::vector<std::string> &command,
                    const std::string &home) {
    std::string words;
    for (const std::string &word : command) words += " " + word;
    std::replace(words.begin(), words.end(), '\n', ' '); // A comment has one line.
    if (home.size() > 1)
        for (size_t at = words.find(home); at != std::string::npos; at = words.find(home, at))
            words.replace(at, home.size(), "~");
    return "# Driver " + driver_version + "\n# Command:" + words + "\n";
}

int Recorder::call(const Call &call, const std::function<int()> &kernel) {
    const int           errno_before = errno;
    std::vector<Memory> before       = copy_memory(call.path, call.request, call.arguments);
    const size_t        mapped       = size_of_mapped_file(call.path, call.request, call.arguments);
    errno                            = errno_before;
    const int           result       = kernel();
    const int           error        = errno;
    std::vector<Memory> after        = copy_again(before);

    {
        std::lock_guard lock(mutex_);
        hide_ids(before);
        hide_ids(after);
        std::string text = introduce(call.file, call.path) + call_line(call, result, error);
        for (size_t i = 0; i < before.size(); i++) {
            text += memory_line("in", before[i]);
            if (after[i].bytes != before[i].bytes) text += memory_line("out", after[i]);
        }
        if (mapped > 0) text += "  size " + std::to_string(mapped) + "\n";
        append_(text);
    }
    errno = error;
    return result;
}

void Recorder::close(int file, const std::string &path) {
    const int       errno_before = errno;
    std::lock_guard lock(mutex_);
    append_(introduce(file, path) + "close " + std::to_string(file) + "\n");
    files_.erase(file);
    errno = errno_before;
}

// Gives the path of a file that the recording does not know yet. A number can also stand for another file
// than before, because there are ways to close a file that we do not see.
std::string Recorder::introduce(int file, const std::string &path) {
    const auto known = files_.find(file);
    if (known != files_.end() && known->second == path) return "";
    files_[file] = path;
    return "file " + std::to_string(file) + " " + path + "\n";
}

// Replaces the numbers that identify a GPU by others, which only tell the GPUs in this recording apart.
void Recorder::hide_ids(std::vector<Memory> &memory) {
    for (Memory &m : memory) {
        const size_t         at    = std::min(m.id.at, m.bytes.size());
        const size_t         size  = std::min(m.id.size, m.bytes.size() - at);
        const std::span      place = std::span(m.bytes).subspan(at, size);
        std::vector<uint8_t> id(place.begin(), place.end());
        if (std::count(id.begin(), id.end(), 0) == std::ssize(id)) continue; // The driver has not set it yet.

        auto known = std::find(ids_.begin(), ids_.end(), id);
        if (known == ids_.end()) known = ids_.insert(known, id);
        std::fill(place.begin(), place.end(), static_cast<uint8_t>(0xab + (known - ids_.begin())));
    }
}

} // namespace culkan::record

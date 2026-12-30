// The library that culkan-record loads into a program. It stands between the program and the C library's
// ioctl() and close(), and writes down what goes to NVIDIA's drivers.
#include "culkan-record/recorder.h"
#include "platform/linux/caller.h"
#include "platform/linux/ending_threads.h"
#include "platform/linux/original.h"
#include "platform/linux/path_of_file.h"

#include <atomic>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <pthread.h>
#include <unistd.h>

using namespace culkan;
using namespace culkan::record;

namespace {

// The process that is being recorded, or 0.
constinit std::atomic<pid_t> g_process = 0;

// This is never deleted, because threads can make calls until the very end.
constinit std::atomic<Recorder *> g_recorder = nullptr;

// Is this thread already working on the recording?
constinit thread_local bool t_busy = false;

// Returns null if a call must not be recorded. Apart from the obvious case, there are two:
//
//   - A signal handler makes the call, and it has interrupted this thread while it was busy. The thread may
//     hold the recorder's lock.
//   - The process is a child that uses our memory until it starts another program (vfork()). Python closes
//     all files in such a child, for example. They stay open for us.
Recorder *recorder_for_this_call() {
    return !t_busy && g_process == getpid() ? g_recorder.load() : nullptr;
}

// ---- The calls of the program ----

// Lives while this thread works on the recording.
class Busy {
public:
    Busy() { t_busy = true; }
    ~Busy() { t_busy = false; }
};

// Makes a call, and writes it down if it goes to one of the drivers.
[[gnu::noinline]] int make_call(Recorder &recorder, const void *call_site, int file, unsigned long request,
                                void *arguments) {
    const Busy             busy;
    PathBuffer             buffer;
    const std::string_view path = path_of(file, buffer);
    if (!is_driver_file(path)) return original_ioctl(file, request, arguments);
    return recorder.call({caller_at(call_site), file, std::string(path), request, arguments},
                         [&] { return original_ioctl(file, request, arguments); });
}

[[gnu::noinline]] void record_close(Recorder &recorder, int file) {
    const Busy             busy;
    PathBuffer             buffer;
    const std::string_view path = path_of(file, buffer);
    if (is_driver_file(path)) recorder.close(file, std::string(path));
}

// ---- The file with the recording ----

std::string driver_version() {
    std::ifstream file("/sys/module/nvidia/version");
    std::string   version;
    return std::getline(file, version) ? version : "of unknown version";
}

std::vector<std::string> own_command() {
    std::ifstream            file("/proc/self/cmdline");
    std::vector<std::string> words;
    for (std::string word; std::getline(file, word, '\0');) words.push_back(word);
    return words;
}

class RecordingFile {
public:
    explicit RecordingFile(std::string path) : path_(std::move(path)) {}

    // If there is a problem, this ends the recording, and the program goes on without it.
    void append(const std::string &events) {
        if (g_process == 0) return; // Another thread had a problem.
        if (created_ || create()) {
            if (write_down(events, 0)) return;
            report_problem();
        }
        g_process = 0;
    }

private:
    // The program can start others, and all of them get here if they use a driver. But only one can create
    // the file, and that is the first. So this one is recorded, and the others are not.
    bool create() {
        const char *home = std::getenv("HOME");
        created_ = write_down(heading(driver_version(), own_command(), home ? home : ""), O_CREAT | O_EXCL);
        if (!created_ && errno != EEXIST) report_problem();
        return created_;
    }

    // The file is only open for this moment. So the program cannot close it by mistake, and its own files
    // get the same numbers as without us.
    bool write_down(const std::string &text, int flags) const {
        const int file = open(path_.c_str(), O_WRONLY | O_APPEND | O_CLOEXEC | flags, 0644);
        if (file < 0) return false;
        std::string_view rest = text;
        while (!rest.empty()) {
            const ssize_t written = write(file, rest.data(), rest.size());
            if (written < 0 && errno == EINTR) continue;
            if (written <= 0) break;
            rest.remove_prefix(static_cast<size_t>(written));
        }
        const int error = errno;
        original_close(file);
        errno = error;
        return rest.empty();
    }

    void report_problem() const {
        std::fprintf(stderr, "culkan-record: cannot write %s: %s\n", path_.c_str(), std::strerror(errno));
    }

    const std::string path_;
    bool              created_ = false;
};

// ---- The start ----

void start_recorder() {
    const char *path = std::getenv("CULKAN_RECORD_FILE");
    if (!path) return;
    auto *file = new RecordingFile(path);
    g_recorder = new Recorder([file](const std::string &events) { file->append(events); });
    g_process  = getpid();
}

[[gnu::constructor]] void on_load() {
    prepare_runtime_for_ending_threads();
    find_original_functions();
    start_recorder();
    // The child of a fork() needs a recorder of its own, because one of our threads may have held the lock.
    pthread_atfork(nullptr, nullptr, start_recorder);
}

} // namespace

// ---- The functions that the program calls now ----
//
// They have no objects with a destructor. ending_threads.h says why.

extern "C" [[gnu::visibility("default")]] int ioctl(int file, unsigned long request, ...) {
    va_list rest;
    va_start(rest, request);
    void *arguments = va_arg(rest, void *);
    va_end(rest);
    Recorder *recorder = recorder_for_this_call();
    if (!recorder) return original_ioctl(file, request, arguments);

    const Cancellation before = forbid_cancellation();
    const int          result = make_call(*recorder, __builtin_return_address(0), file, request, arguments);
    restore_cancellation(before);
    return result;
}

extern "C" [[gnu::visibility("default")]] int close(int file) {
    if (Recorder *recorder = recorder_for_this_call()) {
        const Cancellation before = forbid_cancellation();
        record_close(*recorder, file);
        restore_cancellation(before);
    }
    return original_close(file);
}

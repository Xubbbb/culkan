// Driver calls that CUDA and Vulkan made on a real GPU, and a way to play them back through a driver
// backend without one. culkan-record writes the recordings.
//
// A recording is a text file:
//
//     # RTX 4090, driver 610.43.02                       a comment
//     file 3 /dev/nvidiactl                              the path of file 3
//     call cuda 3 c030462b 0 0                           caller, file, request, result, errno
//       in 0000...                                       the arguments before the call
//       out 0000...                                      and after it, if they changed
//       in@16 0000...                                    the memory that the pointer at byte 16 of the
//       out@16 0000...                                   arguments points to, before and after
//       size 4096                                        how large the file is that the call maps
//     close 3
//
// Calls that no backend needs to understand are listed without their arguments.
#pragma once

#include "core/driver.h"
#include "platform/platform.h"

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace test {

struct RecordedEvent {
    enum class Kind { File, Call, Close };

    // A piece of the caller's memory.
    struct Memory {
        int                  pointer_at; // where the arguments point to it, or -1 for the arguments
        std::vector<uint8_t> before;
        std::vector<uint8_t> after;
    };

    Kind        kind;
    int         file;
    std::string path; // for Kind::File

    // For Kind::Call.
    culkan::Caller      caller;
    unsigned long       request;
    int                 result;
    int                 error;
    std::vector<Memory> memory;
    size_t              size = 0; // of the file that it maps, on Jetson
};

// Loads a file from tests/recordings, or from anywhere else if the path is absolute.
std::vector<RecordedEvent> load_recording(const std::filesystem::path &file);

// Plays recordings back. The kernel driver's answers come from the recording. Calls that the backend
// makes by itself are not in there, so a test answers them in own_call(). They can come from any thread.
//
// Files that the backend opens get numbers from 1000 on, which no recording uses.
class RecordedPlatform : public culkan::Platform {
public:
    // Passes every event to the backend. Fails the test if a caller does not get back what was
    // recorded, for example because the backend did not restore an argument that it had changed.
    void play(culkan::Driver &driver, const std::vector<RecordedEvent> &events);

    // The recorded calls that reached the kernel driver with other arguments than recorded.
    struct Change {
        const RecordedEvent              *call;
        std::vector<std::vector<uint8_t>> sent; // in the order of call->memory
    };
    std::vector<Change> changes;

    // The recorded calls that the backend answered without passing them on.
    std::vector<const RecordedEvent *> answered;

    std::map<std::string, std::string> environment;

    int         driver_call(int file, unsigned long request, void *arguments) override;
    bool        has_device(const char *) override { return false; } // for the choice of the backend
    int         open_device(const char *path) override;
    void        close_device(int file) override;
    int         duplicate(int) override { return -1; }
    size_t      size_of(int) override { return playing_ ? playing_->call.size : 0; }
    std::string path_of(int file) override;
    void       *map(int file, size_t size) override; // ordinary memory, filled with zeros
    void        unmap(void *address, size_t size) override;
    void        set_environment(const char *name, const char *value) override;

protected:
    virtual int own_call(int file, unsigned long request, void *arguments) = 0;

private:
    void play_call(culkan::Driver &driver, const RecordedEvent &call);

    std::mutex                                   mutex_; // protects the files and what is mapped
    std::map<int, std::string>                   files_;
    std::map<void *, std::unique_ptr<uint8_t[]>> maps_;
    int                                          next_file_ = 1000;

    // The recorded call that this thread is playing, and the memory it was given.
    struct Playing {
        const RecordedEvent              &call;
        std::vector<std::vector<uint8_t>> memory;
        bool                              passed_on = false;
    };
    static thread_local Playing *playing_;
};

} // namespace test

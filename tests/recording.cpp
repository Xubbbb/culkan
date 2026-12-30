#include "recording.h"

#include "test.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace test {
namespace {

std::vector<uint8_t> from_hex(const std::string &text) {
    std::vector<uint8_t> bytes(text.size() / 2);
    for (size_t i = 0; i < bytes.size(); i++)
        bytes[i] = static_cast<uint8_t>(std::stoul(text.substr(2 * i, 2), nullptr, 16));
    return bytes;
}

culkan::Caller caller_from(const std::string &name) {
    if (name == "cuda") return culkan::Caller::Cuda;
    if (name == "graphics") return culkan::Caller::Graphics;
    return culkan::Caller::Other;
}

} // namespace

std::vector<RecordedEvent> load_recording(const std::filesystem::path &file) {
    std::ifstream in(CULKAN_RECORDINGS / file);
    if (!in) throw std::runtime_error("there is no recording " + file.string());

    std::vector<RecordedEvent> events;
    for (std::string line; std::getline(in, line);) {
        std::istringstream words(line);
        std::string        what;
        if (!(words >> what) || what[0] == '#') continue;

        if (what == "file" || what == "call" || what == "close") {
            RecordedEvent &event = events.emplace_back();
            if (what == "file") {
                event.kind = RecordedEvent::Kind::File;
                words >> event.file >> event.path;
            } else if (what == "close") {
                event.kind = RecordedEvent::Kind::Close;
                words >> event.file;
            } else {
                event.kind = RecordedEvent::Kind::Call;
                std::string caller;
                words >> caller >> event.file >> std::hex >> event.request >> std::dec >> event.result >>
                    event.error;
                event.caller = caller_from(caller);
            }
        } else if (what == "size") {
            words >> events.back().size;
        } else {
            // in, out, in@16 or out@16. An `out` belongs to the `in` before it.
            const size_t at = what.find('@');
            std::string  bytes;
            words >> bytes;
            std::vector<RecordedEvent::Memory> &memory = events.back().memory;
            if (what.rfind("in", 0) == 0) {
                const int pointer_at = at == std::string::npos ? -1 : std::stoi(what.substr(at + 1));
                memory.push_back({pointer_at, from_hex(bytes), from_hex(bytes)});
            } else {
                memory.back().after = from_hex(bytes);
            }
        }
    }
    return events;
}

thread_local RecordedPlatform::Playing *RecordedPlatform::playing_ = nullptr;

void RecordedPlatform::play(culkan::Driver &driver, const std::vector<RecordedEvent> &events) {
    for (const RecordedEvent &event : events) {
        switch (event.kind) {
        case RecordedEvent::Kind::File: {
            std::lock_guard lock(mutex_);
            files_[event.file] = event.path;
            break;
        }
        case RecordedEvent::Kind::Call: play_call(driver, event); break;
        case RecordedEvent::Kind::Close:
            driver.on_close(event.file);
            RecordedPlatform::close_device(event.file);
            break;
        }
    }
}

void RecordedPlatform::play_call(culkan::Driver &driver, const RecordedEvent &call) {
    // Give the backend a copy of the caller's memory, with pointers that are valid here.
    Playing                           playing{call, {}};
    std::vector<std::vector<uint8_t>> expected;
    for (const RecordedEvent::Memory &m : call.memory) {
        playing.memory.push_back(m.before);
        expected.push_back(m.after);
    }
    for (size_t i = 1; i < call.memory.size(); i++) {
        const auto pointer_at = static_cast<size_t>(call.memory[i].pointer_at);
        void      *address    = playing.memory[i].data();
        std::memcpy(&playing.memory[0][pointer_at], &address, sizeof address);
        std::memcpy(&expected[0][pointer_at], &address, sizeof address);
    }

    void *arguments  = playing.memory.empty() ? nullptr : playing.memory[0].data();
    playing_         = &playing;
    const int result = driver.on_call({call.caller, call.file, call.request, arguments});
    playing_         = nullptr;

    if (!playing.passed_on) answered.push_back(&call);
    CHECK_EQ(result, call.result);
    if (playing.memory != expected) {
        std::printf("a call to file %d with request %lx did not get back what was recorded\n", call.file,
                    call.request);
        fail();
    }
}

int RecordedPlatform::driver_call(int file, unsigned long request, void *arguments) {
    Playing *playing = playing_;
    if (!playing || playing->passed_on || request != playing->call.request || file != playing->call.file ||
        arguments != (playing->memory.empty() ? nullptr : playing->memory[0].data()))
        return own_call(file, request, arguments);
    playing->passed_on = true;

    const RecordedEvent               &call   = playing->call;
    std::vector<std::vector<uint8_t>> &memory = playing->memory;
    for (size_t i = 0; i < memory.size(); i++) {
        std::vector<uint8_t> before = call.memory[i].before;
        if (i == 0) // The pointers are ours.
            for (size_t k = 1; k < memory.size(); k++) {
                const auto pointer_at = static_cast<size_t>(call.memory[k].pointer_at);
                std::memcpy(&before[pointer_at], &memory[0][pointer_at], sizeof(void *));
            }
        if (memory[i] == before) continue;
        changes.push_back({&call, memory});
        break;
    }

    // Only write what the driver wrote, so that everything else stays as the backend sent it.
    for (size_t i = 0; i < memory.size(); i++) {
        const RecordedEvent::Memory &m = call.memory[i];
        for (size_t b = 0; b < m.after.size(); b++)
            if (m.after[b] != m.before[b]) memory[i][b] = m.after[b];
    }
    errno = call.error;
    return call.result;
}

int RecordedPlatform::open_device(const char *path) {
    std::lock_guard lock(mutex_);
    files_[next_file_] = path;
    return next_file_++;
}

void RecordedPlatform::close_device(int file) {
    std::lock_guard lock(mutex_);
    files_.erase(file);
}

std::string RecordedPlatform::path_of(int file) {
    std::lock_guard lock(mutex_);
    const auto      found = files_.find(file);
    return found == files_.end() ? "" : found->second;
}

void *RecordedPlatform::map(int, size_t size) {
    std::lock_guard lock(mutex_);
    auto            memory  = std::make_unique<uint8_t[]>(size);
    void           *address = memory.get();
    maps_[address]          = std::move(memory);
    return address;
}

void RecordedPlatform::unmap(void *address, size_t) {
    std::lock_guard lock(mutex_);
    maps_.erase(address);
}

void RecordedPlatform::set_environment(const char *name, const char *value) { environment[name] = value; }

} // namespace test

// A stand-in for nvgpu, nvmap and the GPU of a Jetson AGX Orin.
//
// It keeps track of what a program and Culkan create, and refuses what the real drivers refuse. It also
// runs the commands that they give to the GPU. A test fails if one of them does something that would
// crash the real driver or make the GPU fault, or if Culkan uses a file that is not open any more.
//
// It can play a recording. The answers then come from the recording, and the stand-in checks that it
// would have given the same ones. Calls that are not in the recording it answers by itself. The recording
// does not contain the commands that the GPU got.
#pragma once

#include "drivers/nvgpu/structures.h"
#include "recording.h"

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace test {

class FakeNvgpu : public RecordedPlatform {
public:
    // ---- What programs create ----

    struct Memory {
        std::vector<uint32_t> words;
        bool                  allocated = false;
    };
    using MemoryPointer = std::shared_ptr<Memory>;

    struct AddressSpace {
        std::map<uint64_t, MemoryPointer> mapped;   // by the address on the GPU
        std::map<uint64_t, uint64_t>      reserved; // the sizes of what the program has reserved, by the address
        uint64_t                          next_address = 0;
    };

    struct Channel;

    struct Group {
        int                                               run_list = -1; // that of its first channel
        std::map<uint32_t, std::shared_ptr<AddressSpace>> subcontexts;
        std::set<Channel *>                               channels;
        std::shared_ptr<AddressSpace>                     graphics_in; // the one of the graphics channels
        int                                               cache_calls = 0;
        bool                                              changing    = false; // by the driver

        // Does the GPU save the data of depth culling when it leaves the context? It does that in `graphics_in`.
        bool saves_depth_culling = false;

        // What the commands have done on the GPU.
        uint32_t mode         = 1; // 1 is intra-SM
        uint32_t quota        = 0;
        int      mode_changes = 0;

        // The address of the switch buffer, or 0 if Vulkan's driver has not set one up, and the subcontext in
        // which the macro engine was used last.
        uint64_t                switch_buffer = 0;
        std::optional<uint32_t> macro_engine_in;
    };

    // Commands that wait for the GPU.
    struct Job {
        uint64_t address;
        size_t   words;
    };

    struct Channel {
        bool                          of_culkan = false;
        int                           run_list  = 0;
        std::shared_ptr<AddressSpace> address_space;
        std::shared_ptr<Group>        group; // null if it is in none, or not any more
        uint32_t                      subcontext      = 0;
        bool                          depth_culling   = false;
        bool                          watchdog        = true;
        bool                          started         = false;
        bool                          accepts_nothing = false; // The driver has given it up.
        bool                          ring_is_full    = false;
        std::deque<Job>               waiting;
        uint32_t                      selected_type = 0; // by a command
        uint32_t                      semaphore[4]  = {};
        std::vector<uint32_t>         parameters; // of the last macro
    };

    // Return null if the file is something else.
    std::shared_ptr<AddressSpace> address_space(int file) { return find<AddressSpace>(file); }
    std::shared_ptr<Group>        group(int file) { return find<Group>(file); }
    std::shared_ptr<Channel>      channel(int file) { return find<Channel>(file); }
    MemoryPointer                 memory(int file) { return find<Memory>(file); }

    // Culkan's own channel in a group, or null if there is none.
    Channel *channel_of_culkan(const Group &group);

    // Lists what still exists. Empty if everything was closed and freed.
    std::string leftovers();

    // ---- Settings ----

    uint32_t architecture   = 0x170; // GA10B
    uint32_t implementation = 0xb;

    std::map<uint32_t, int> refused; // Requests that are refused if Culkan makes them, and with what.
    std::string             missing_device;
    bool                    cannot_map                 = false; // memory for the CPU
    bool                    nvmap_knows_nodes          = true;  // see AllocateMemoryArgs
    uint32_t                first_subcontext_of_culkan = 1;
    uint64_t                first_address              = 0x100000; // in new address spaces
    int                     lowest_file                = 100; // New files get numbers from here on.
    bool                    slow = false; // Does the driver take a moment to change a context?

    // What another thread does right before or after a call of Culkan with this request. This happens
    // once.
    std::map<uint32_t, std::function<void()>> before, after;

    // While it is busy, the GPU does not run any commands. Usually that is over in a moment, and Culkan
    // has to wait for it when the context changes. If the GPU hangs, nobody can.
    void set_busy(bool busy);
    bool hangs = false;

    // If this is off, the GPU runs commands, but nobody gets to know that it has finished them.
    bool writes_semaphores = true;

    // ---- For programs ----

    // While this exists, the calls of a thread belong to this call of the program. All others are
    // Culkan's own, and so is this one if Culkan sends it to another file.
    struct ProgramCall {
        explicit ProgramCall(const culkan::DriverCall &call) : outer(std::exchange(current, &call)) {}
        ~ProgramCall() { current = outer; }
        static thread_local const culkan::DriverCall *current;
        const culkan::DriverCall                     *outer;
    };

    int  open_control_file();
    int  allocate_memory(const std::vector<uint32_t> &words); // returns a file
    void close_file(int file, bool culkan_knows = true);

    // CUDA gives commands to the GPU without a driver call, so Culkan does not see them.
    void run_without_driver_call(int channel, const std::vector<uint32_t> &commands);

    // Plays events one by one, and also closes the files. `changes` and `answered` stay valid.
    void play_events(culkan::Driver &driver, const std::vector<RecordedEvent> &events);

    // ---- Culkan's own calls ----

    struct Call {
        int                  file;
        uint32_t             request;
        std::vector<uint8_t> arguments; // afterwards
        int                  result;
    };
    std::vector<Call> calls_of_culkan; // without those that ask what kind of GPU this is
    bool              was_asked_about_gpu = false;
    int               count_calls_of_culkan(uint32_t request);

    int   driver_call(int file, unsigned long request, void *arguments) override;
    bool  has_device(const char *path) override;
    int   open_device(const char *path) override;
    void  close_device(int file) override;
    int   duplicate(int file) override;
    size_t size_of(int file) override;
    void *map(int file, size_t size) override;
    void  unmap(void *address, size_t size) override;
    void  set_environment(const char *name, const char *value) override;

    // Nobody looks at the path. It is only empty if the file is not open.
    std::string path_of(int file) override;

private:
    enum class Device { Control, Nvmap };
    using File = std::variant<Device, std::shared_ptr<AddressSpace>, std::shared_ptr<Group>,
                              std::shared_ptr<Channel>, MemoryPointer>;

    int own_call(int file, unsigned long request, void *arguments) override;
    int answer(int file, uint32_t request, void *arguments);
    int answer_control(uint32_t request, void *arguments);
    int answer_nvmap(uint32_t request, void *arguments);
    int answer_address_space(const std::shared_ptr<AddressSpace> &space, uint32_t request,
                             void *arguments);
    int answer_group(const std::shared_ptr<Group> &group, uint32_t request, void *arguments);
    int answer_channel(Channel &channel, uint32_t request, void *arguments);

    int  create_subcontext(Group &group, culkan::nvgpu::CreateSubcontextArgs &args);
    int  add_channel(const std::shared_ptr<Group> &group, const culkan::nvgpu::AddChannelArgs &args);
    int  submit(Channel &channel, const culkan::nvgpu::SubmitArgs &args);
    void change_context(const Channel &channel);
    void leave_group(Channel &channel, bool closed);
    void vulkan_takes_apart(const Group &group);

    int map(AddressSpace &space, culkan::nvgpu::MapOnGpuArgs &args);

    void run_commands(Channel &channel);
    void run(Channel &channel, const uint32_t *commands, size_t words);
    void run_command(Channel &channel, uint32_t method, uint32_t value);
    void use_macro_engine(const Channel &channel);

    static MemoryPointer memory_at(const AddressSpace &space, uint64_t address);

    template <typename T> std::shared_ptr<T> find(int file) {
        std::lock_guard lock(mutex_);
        const auto      found = files_.find(file);
        const auto     *object =
            found == files_.end() ? nullptr : std::get_if<std::shared_ptr<T>>(&found->second);
        return object ? *object : nullptr;
    }
    int add_file(File file);

    // Gives up the lock while something else happens. This only works in the middle of a driver call.
    template <typename Action> void let_others_in(Action action) {
        mutex_.unlock();
        action();
        mutex_.lock();
    }

    void repeat(int file, uint32_t request, std::vector<uint8_t> &arguments, void *outcome, int result);

    // About the call that this thread is making.
    static thread_local bool is_recorded_; // Does the answer come from a recording?
    static thread_local bool by_culkan_;   // Is it one of Culkan's own?

    std::recursive_mutex mutex_; // protects everything below, and everything that is public
    std::map<int, File>  files_;
    int                  recorded_file_ = -1; // the number that the next new file has in the recording
    int                  mapped_file_   = -1; // the file that was mapped last in the recording
    bool                 busy_          = false;

    std::map<uint32_t, MemoryPointer> memory_; // by nvmap's numbers
    std::map<void *, MemoryPointer>   mapped_; // for the CPU
    uint32_t                          memory_so_far_ = 0;

    std::deque<std::vector<RecordedEvent>> played_;
    std::atomic<bool>                            is_playing_ = false;
};

} // namespace test

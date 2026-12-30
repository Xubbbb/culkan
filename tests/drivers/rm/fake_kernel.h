// Stands in for NVIDIA's kernel driver and for the GPU, so that the backend can be tested without
// either of them.
//
// It answers calls as the real driver does, and keeps track of everything that exists. Calls from a
// recording are answered by the recording, but it learns from them too. The GPU runs the commands
// that arrive on Culkan's own channels, and writes them down.
//
// The test fails if the backend does something that a real GPU would not forgive. For example, no
// command may be waiting while Vulkan's driver changes a context, and no channel of Culkan may be
// left in a context that Vulkan takes apart.
#pragma once

#include "drivers/rm/structures.h"
#include "recording.h"

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace test {

using culkan::rm::Handle;

struct FakeGpu {
    uint32_t              architecture   = 0x190; // an RTX 4090
    uint32_t              implementation = 0x2;
    std::vector<unsigned> tpcs           = {5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6}; // in each GPC
    uint8_t               bus            = 1;
    uint32_t              minor          = 0; // the N in /dev/nvidia<N>
    culkan::rm::GpuUuid   uuid           = {};
};

// Another RTX 4090 in the same machine.
FakeGpu second_gpu();

// The type of all compute objects on a GPU.
uint32_t compute_type_of(const FakeGpu &gpu);

// A context, as the GPU sees it. Handles in different clients can refer to the same one.
struct FakeContext {
    culkan_mode_t mode  = CULKAN_INTER_SM;
    unsigned      quota = 22; // NVIDIA's own
    culkan_cap_t  cap   = CULKAN_CAP_BESIDE_GRAPHICS;

    bool saves_depth_culling = false;
    bool is_busy             = false; // The GPU does not get to Culkan's commands.

    // Null if Vulkan's driver has not allocated one.
    std::shared_ptr<int> switch_buffer; // identifies the memory
    uint64_t             switch_buffer_address = 0;

    // The subcontext in which the macro engine was used last, as its client and its handle. If the engine is
    // used in another one, it first saves its state in this one, unless it has been told to drop it.
    std::pair<Handle, Handle> macro_engine_in;
    bool                      saves_macro_engine_state = true;

    // Has Vulkan's driver begun to take the context apart? Then it does not use the engine any more.
    bool vulkan_leaves = false;

    // The commands that have arrived through Culkan's channel, such as "quota 20".
    std::vector<std::string> commands;
};

class FakeKernel : public RecordedPlatform {
public:
    FakeKernel() = default;
    ~FakeKernel() override;

    // ---- How it behaves ----

    // The driver's version decides what its structures look like. If it is asked, it may tell
    // something else.
    culkan::rm::Version        version = {610, 43, 2};
    std::optional<std::string> told_version;

    std::vector<FakeGpu> gpus = {FakeGpu{}}; // in the driver's order

    // Which of Culkan's own calls fail? `number` says which call it is, and `subject` is the type of
    // the new object or the number of the command. The first two stand for calls that are not made
    // with ioctl().
    static constexpr unsigned long kOpenDevice = 1000;
    static constexpr unsigned long kMapDevice  = 1001;
    using Refusal = std::function<bool(unsigned long number, uint32_t subject)>;
    Refusal refuse;

    // The same for calls of the program. This does not work with recordings.
    Refusal refuse_program;

    // The driver usually refuses with a status. If this is true, ioctl() itself fails.
    bool refusals_are_errors = false;

    // If this is true, the structures of nvidia-uvm have more fields than Culkan knows. They are in front of
    // the status.
    bool uvm_has_new_fields = false;

    // This is called right before each of Culkan's own calls to RM. Here, a test can do something that
    // another thread of the program might do at just that moment.
    std::function<void(unsigned number)> before_own_call;

    // The same for the moment when the driver has done something for the program, but Culkan does not know the
    // result yet.
    std::function<void()> after_program_call;

    // The GPU runs what has arrived when this is called.
    void run_gpu();

    // Lets the GPU work by itself from now on.
    void start_gpu();

    // Lets the GPU work by itself as long as this lives. Calls in which Culkan waits for the GPU need it.
    class WorkingGpu {
    public:
        explicit WorkingGpu(FakeKernel &kernel);
        ~WorkingGpu() { kernel_.gpu_is_needed_--; }

    private:
        FakeKernel &kernel_;
    };

    // While this is true, the GPU does nothing.
    std::atomic<bool> gpu_hangs = false;

    // While this is true, the GPU does not get past the end of a send. It has run the commands, but it
    // does not write down that it has finished them.
    std::atomic<bool> gpu_stays_in_send = false;

    // Vulkan's driver has commands of its own that change a context.
    void change_context(Handle client, Handle group,
                        const std::function<void(FakeContext &)> &change);

    std::string environment_variable(const std::string &name);

    // ---- What has happened ----

    // The calls that the backend has made by itself, such as "create 9067".
    std::vector<std::string> own_calls;

    FakeContext context(Handle client, Handle group);

    // How many of CUDA's channels run in a context together with Vulkan's.
    int shared_channels();

    // Everything that the backend has created and not freed again. Empty if there is nothing.
    std::string leftovers();

    // The same, but only what the backend has created for CUDA. Its channels in Vulkan's contexts stay as long
    // as these do.
    std::string leftovers_for_cuda();

    // ---- For programs that are not recorded ----

    // Before a thread of the program makes a call, it announces the arguments here. This tells its
    // calls apart from those of the backend. Returns what was announced before.
    static const void *announce(const void *arguments);

    // A program is about to free this object and everything below it. Culkan hears of that before the kernel.
    void expect_free(Handle client, Handle object);

    int  open_for_program(const char *path);
    void close_for_program(int file);

    // A device of somebody else, which accepts every call.
    static constexpr const char *kOtherDevice = "/dev/other";

    // ---- For the backend ----

    int         driver_call(int file, unsigned long request, void *arguments) override;
    int         open_device(const char *path) override;
    void        close_device(int file) override;
    std::string path_of(int file) override;
    void       *map(int file, size_t size) override;
    void        unmap(void *address, size_t size) override;
    void        set_environment(const char *name, const char *value) override;

protected:
    int own_call(int file, unsigned long request, void *arguments) override;

private:
    int do_call(int file, unsigned long request, void *arguments);

    using Key = std::pair<Handle, Handle>; // client and object

    // How the GPU says that it has finished a send: it writes a number to an address.
    struct Report {
        uint64_t address = 0;
        uint32_t number  = 0;
    };

    struct Object {
        uint32_t type   = 0;
        Handle   parent = 0;
        bool     ours   = false; // created by the backend
        int      file   = -1;    // of a client
        uint32_t gpu    = 0;     // of a device

        // Of a channel group, and of everything below it.
        std::shared_ptr<FakeContext> context;
        bool                         is_vulkans = false;

        // Has the program begun to free it? Then the GPU does not work for it any more.
        bool is_ending = false;

        // Of something that can be mapped.
        std::shared_ptr<int> memory;
        bool                 could_be_switch_buffer = false;
        uint64_t             size                   = 0;
        uint64_t             gpu_address            = 0;
        uint64_t             highest_address        = 0; // of a range of addresses
        uint8_t             *cpu_address            = nullptr;

        // Of a channel.
        uint32_t flags           = 0;
        Handle   subcontext      = 0;
        uint64_t ring            = 0;
        uint32_t ring_entries    = 0;
        uint32_t next_entry      = 0;
        Handle   control_memory  = 0;
        uint64_t control_offset  = 0;
        uint32_t doorbell_number = 0;
        bool     has_engine      = false;
        bool     started         = false;
        bool     doorbell_rang   = false;

        // Of the send that the GPU is in the middle of.
        std::optional<Report> report;
    };

    // Addresses that are reserved for CUDA, on all GPUs at once, and the memory that is mapped there on
    // each of them.
    struct Range {
        uint64_t                                            size = 0;
        bool                                                ours = false;
        std::map<culkan::rm::GpuUuid, std::shared_ptr<int>> memory;
    };
    struct UvmFile {
        std::map<culkan::rm::GpuUuid, Key> address_spaces;
        std::map<uint64_t, Range>          ranges;
    };

    // What the driver does with a call. These return its status.
    int      answer(int file, unsigned long request, void *arguments, bool ours);
    int      answer_uvm(int file, unsigned long request, void *arguments, bool ours);
    uint32_t create(int file, culkan::rm::CreateArgs &args);
    uint32_t check_creation(int file, const culkan::rm::CreateArgs &args);
    uint32_t duplicate_object(int file, culkan::rm::DuplicateArgs &args);
    uint32_t free(int file, const culkan::rm::FreeArgs &args);
    uint32_t control(int file, culkan::rm::ControlArgs &args);
    uint32_t allocate(int file, culkan::rm::AllocateMemoryArgs &args);
    uint32_t map_for_cpu(int file, const culkan::rm::MapForCpuArgs &args);
    uint32_t list_cards(culkan::rm::ListCardsArgs &args);
    uint32_t reserve_range(int file, const culkan::rm::ReserveRangeArgs &args, bool ours);
    template <typename Args> uint32_t map_on_gpu(int file, Args &args);
    template <typename Args> uint32_t map_into_range(int file, const Args &args);

    // What changes because of a call that succeeded.
    void learn(int file, unsigned long request, const void *arguments, bool ours);
    void learn_uvm(int file, unsigned long request, const void *arguments);
    void learn_creation(int file, const culkan::rm::CreateArgs &args, bool ours);
    void learn_duplicate(const culkan::rm::DuplicateArgs &args, bool ours);
    void learn_free(Handle client, Handle object, bool ours);
    void learn_command(const culkan::rm::ControlArgs &args);
    void learn_allocation(const culkan::rm::AllocateMemoryArgs &args);
    template <typename Args> void learn_mapping(const Args &args);

    Object  *find(Handle client, Handle object);
    Handle   device_of(Handle client, const Object &object);
    FakeGpu &gpu_of(Handle client, const Object &object);
    bool     accepts(int file, Handle client);
    bool     is_below(const Key &key, Handle ancestor);
    bool     is_shared(const Object &object);
    bool     is_vulkans_client(Handle client);
    void     check_macro_engine(const std::vector<Key> &freed);
    void     check_shared_contexts();

    void                  check_quiet(std::unique_lock<std::mutex> &lock, const culkan::rm::ControlArgs &args);
    void                  hear_doorbells();
    void                  run_channel(Handle client, Object &channel);
    void                  start_send(const Key &device, Object &channel);
    bool                  finish_send(const Key &device, Object &channel);
    std::optional<Report> execute(Handle client, Object &channel, const uint32_t *words, uint32_t count);
    bool                  is_waiting(Handle client, const Object &channel);
    uint32_t              end_of_ring(Handle client, const Object &channel);
    uint32_t             *at_gpu_address(const Key &device, uint64_t address);

    std::mutex              mutex_; // protects everything below, and what the public functions return
    std::map<Key, Object>   objects_;
    std::map<int, UvmFile>  uvm_files_;
    std::map<int, Key>      attached_;   // by file: what the next mapping of the file shows
    std::map<int, int>      registered_; // by file of a GPU: the client's file that it belongs to
    std::map<void *, Key>   mappings_;
    std::set<int>           own_files_;
    std::map<Key, uint64_t> next_address_; // by device
    Handle                  next_client_   = 0xc1e00000;
    Handle                  next_object_   = 0xda000000;
    uint32_t                next_doorbell_ = 1;
    bool                    was_recorded_  = false;

    // The GPU works by itself while somebody needs that.
    std::atomic<int>  gpu_is_needed_ = 0;
    std::atomic<bool> gpu_ends_      = false;
    std::once_flag    gpu_started_;
    std::thread       gpu_;
};

} // namespace test

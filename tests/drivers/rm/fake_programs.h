// Stand-ins for the two libraries that make driver calls: Vulkan's driver and CUDA. They make the
// same calls as the real ones, as far as the backend looks at them, and in the same order.
//
// After each call, they check that they got back what they would have got without Culkan.
#pragma once

#include "core/session.h"
#include "fake_kernel.h"

#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <vector>

namespace test {

// A process with Culkan in it.
struct Process {
    explicit Process(const culkan::Config &config = {});

    // Starts Culkan's backend. The process does this by itself unless the test wants to change the
    // kernel before.
    void start();

    culkan_status_t status(unsigned gpu = 0) const;

    FakeKernel      kernel;
    culkan::Session session;
};

culkan::Config with_quota(unsigned quota);
culkan::Config without_sharing(culkan::Config config = {});

class FakeLibrary {
public:
    FakeLibrary(Process &process, culkan::Caller caller);

    // Makes a call. The GPU then runs what has arrived, unless it works by itself.
    int call(int file, unsigned long request, void *arguments);
    template <typename Args> int call_rm(Args &args);

    // Wraps all calls to RM in NV_ESC_IOCTL_XFER_CMD from now on.
    bool wraps_calls = false;

    // This is called right before each call. Here, a test can do something that another thread of the program
    // might do at just that moment.
    std::function<void()> before_call;

    // These return whether the driver has done it.
    bool create(Handle parent, Handle object, uint32_t type, void *parameters = nullptr,
                size_t size = 0);
    bool command(Handle object, uint32_t command, void *parameters = nullptr, size_t size = 0);
    bool free(Handle object);

    Handle client() const { return client_; }
    int    file() const { return file_; }

    // The process closes a file without freeing anything before.
    void close(int file);

protected:
    // Takes the first handle from `first` on that is not in use. The real libraries also use handles
    // again after they have freed them.
    Handle new_handle(Handle first);
    bool   schedule(Handle object, uint32_t command);
    Handle create_client();

    Process             &process_;
    const culkan::Caller caller_;
    int                  file_   = -1;
    Handle               client_ = 0;

private:
    std::mutex       mutex_;
    std::set<Handle> used_;
};

// Several threads can use the same one, unless they use different GPUs.
class FakeVulkan : public FakeLibrary {
public:
    // vkCreateInstance(). The driver opens every GPU and creates a context for itself. We only have
    // recordings from machines with one GPU, so doing this on each of several is a guess.
    explicit FakeVulkan(Process &process, uint32_t gpu = 0, bool has_doorbell = true);

    // From now on, everything below is about this GPU.
    void use_gpu(uint32_t gpu) { gpu_ = gpus_.at(gpu); }

    // What can be different about a VkDevice.
    struct Options {
        int  async_queues               = 1;
        bool switch_buffer              = true;
        bool channel_without_subcontext = false;
        bool early_depth_culling        = false; // before the async compute channel exists
        int  more_memory                = 0;     // pieces that are allocated with the first queue
    };

    // A VkDevice.
    struct Device {
        Handle              group = 0;  // the one with async compute
        std::vector<Handle> channels;   // in there. The first one is for graphics.
        std::vector<Handle> subcontexts;
        std::vector<Handle> starts;     // for each queue, the memory with the commands that start it.
                                        // 0 if it has started.
        std::vector<Handle> memory;     // everything else
        Handle              other_group = 0; // This one is only for graphics.
    };
    Device create_device(const Options &options);
    Device create_device() { return create_device(Options{}); }
    void   destroy_device(const Device &device);

    // The GPU runs the commands with which a queue starts, and the driver frees their memory.
    void start_queue(Device &device, size_t queue = 0);

    // The program allocates memory, and frees it again.
    struct Memory {
        uint64_t size       = 0x10000;
        uint32_t attributes = 0;
        uint32_t owner      = culkan::rm::kOwnerIsGraphics;
        uint64_t mapped     = 0; // how much of it. 0 means everything.
    };
    Handle allocate_memory(const Memory &what);
    Handle allocate_memory() { return allocate_memory(Memory{}); }
    void   free_memory(Handle memory);

    bool save_depth_culling(Handle channel);

    FakeContext context(const Device &device) {
        return process_.kernel.context(client_, device.group);
    }

private:
    struct Gpu {
        uint32_t number    = 0;
        Handle   device    = 0;
        Handle   subdevice = 0;
    };

    Handle create_group();
    Handle create_subcontext(Handle group);
    Handle create_channel(Handle group, Handle subcontext, uint32_t flags);

    bool             stays_inter_sm_; // Has somebody asked the driver for that?
    std::vector<Gpu> gpus_;
    Gpu              gpu_;

    std::mutex               mutex_; // protects what follows
    std::map<Handle, Handle> addresses_; // for each piece of memory, what reserves its addresses
};

// Several threads can use the same one.
class FakeCuda : public FakeLibrary {
public:
    // cuInit(), which opens every GPU.
    explicit FakeCuda(Process &process);

    // A CUcontext.
    struct Context {
        uint32_t            gpu        = 0;
        Handle              group      = 0;
        Handle              subcontext = 0;
        std::vector<Handle> channels;
        Handle              copy_group = 0;
        bool                works      = false; // false if CUDA got an error and has given up
    };
    Context create_context(uint32_t gpu = 0);
    void    destroy_context(Context &context);

    // The two halves of create_context().
    Context create_group(uint32_t gpu = 0);
    void    create_channels(Context &context);

    // Creates one more channel in a context that works.
    bool create_channel(Context &context, bool second_queue);

    // Keeps its address spaces from now on, even if there is no context that uses them.
    bool keeps_address_spaces = false;

    // Closes nvidia-uvm and opens it again.
    void reopen_uvm();

    int uvm_file() const { return uvm_file_; }

private:
    struct Gpu {
        Handle device        = 0;
        Handle subdevice     = 0;
        Handle address_space = 0;
        bool   is_registered = false; // Is the address space registered with nvidia-uvm?
        int    contexts      = 0;
    };
    std::mutex       mutex_; // protects what is in gpus_
    std::vector<Gpu> gpus_;
    int              uvm_file_ = -1;
};

} // namespace test

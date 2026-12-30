// A program that uses CUDA and Vulkan on Jetson, as far as that matters to Culkan.
//
// It makes the calls that the real libraries make (see tests/recordings/orin-540.4.0-*.txt), in the
// same order. All of them go through Culkan, and the test fails if one of them does not succeed.
#pragma once

#include "core/driver.h"
#include "fake_nvgpu.h"

#include <cstdint>
#include <set>
#include <vector>

namespace test {

class FakeProgram {
public:
    FakeProgram(culkan::Driver &driver, FakeNvgpu &nvgpu) : driver_(driver), nvgpu_(nvgpu) {}

    // ---- Vulkan ----

    // Vulkan's driver selects intra-SM mode with the first commands of each channel. Depending on the
    // version, the GPU gets these when the channel is created, or when the program uses it for the first
    // time. If the driver is asked to stay in inter-SM mode, it selects that when it creates a channel.
    enum class SelectsMode { AtCreation, AtFirstUse, Never } selects_mode = SelectsMode::AtFirstUse;

    // Does the program want queues for async compute? Vulkan's driver only sets up a switch buffer then.
    bool has_async_compute = true;

    // The driver sets this quota when it creates a queue.
    static constexpr unsigned kQuotaOfVulkan = 2;

    struct Vulkan {
        int              control = -1, address_space = -1;
        std::vector<int> small_groups; // for work of the driver itself, with one channel each
        std::vector<int> others;       // and these are the channels
        int              group = -1;   // where the program renders
        std::vector<int> graphics;     // its channels. There is one of each kind for a queue.
        std::vector<int> async_compute;
        std::set<int>    used; // the channels that the program has used
        bool             stays_inter_sm = false;
        uint64_t         switch_buffer  = 0; // its address, or 0 if there is none

        FakeNvgpu::MemoryPointer commands;         // memory for commands,
        uint64_t                 address      = 0; // where the GPU sees it,
        size_t                   next_command = 0; // and how much of it is in use

        std::vector<int> files() const;
    };
    Vulkan create_vulkan_device(size_t queues = 3);
    void   render(Vulkan &vulkan) { use(vulkan, vulkan.graphics.front()); }
    void   use_async_compute(Vulkan &vulkan) { use(vulkan, vulkan.async_compute.back()); }
    void   use(Vulkan &vulkan, int channel);
    void   destroy(const Vulkan &vulkan);

    // ---- CUDA ----

    struct Cuda {
        int              control = -1, address_space = -1;
        int              group = -1; // for kernels
        std::vector<int> channels;
        std::vector<int> copy_groups;
        std::vector<int> copy_channels;

        std::vector<int> files() const;
    };
    Cuda create_cuda_context();
    void clear_memory(const Cuda &cuda); // CUDA uses the macro engine for this.
    void destroy(const Cuda &cuda);

    // CUDA keeps its control file and its address space when it destroys a context, for the next one.
    Cuda replace_cuda_context(const Cuda &old);

    // On desktop GPUs, CUDA uses the macro engine to clear a little memory, which programs often do in a new context.
    // Nobody has seen that on an Orin, but it must not matter.
    bool cuda_uses_macro_engine = true;

    // The steps of create_cuda_context().
    Cuda start_cuda();
    int  add_cuda_channel(Cuda &cuda);
    void finish_cuda(Cuda &cuda);

    // ---- Calls ----

    // Returns 0, or errno if the call fails.
    int try_call(int file, uint32_t request, void *arguments);

    // Returns the arguments as they are after the call. The test fails if the call does.
    template <typename Args> Args call(int file, uint32_t request, Args args) {
        check(try_call(file, request, &args), file, request);
        return args;
    }

    int  open_control_file(); // and asks what kind of GPU this is
    void close(int file);
    int  create_channel(int control, int address_space, int run_list);
    void remove_channel(int group, int channel);
    uint64_t allocate_on_gpu(int address_space, size_t size); // returns the address

    // Submissions with commands that have no effect, and without any commands.
    void submit_something(int channel, int address_space);
    void submit_nothing(int channel) { submit(channel, 0, 0); }

private:
    static void check(int error, int file, uint32_t request);

    int      create_address_space(int control);
    int      create_group(int control);
    uint32_t create_subcontext(int group, int address_space, uint32_t type);
    int      create_graphics_channel(Vulkan &vulkan, int group);
    void select_mode_at_creation(Vulkan &vulkan, int channel);
    void     start_group(Cuda &cuda);
    uint64_t map_on_gpu(int address_space, int memory); // returns the address
    void     submit(int channel, uint64_t address, size_t words);
    void     submit(Vulkan &vulkan, int channel, const std::vector<uint32_t> &commands);

    culkan::Driver &driver_;
    FakeNvgpu      &nvgpu_;
};

} // namespace test

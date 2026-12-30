// Calls with arguments that are missing, too short or none of Culkan's business. The driver answers
// them by itself. The address sanitizer notices if the backend reads more than there is.
#include "fake_programs.h"
#include "test.h"

#include <memory>
#include <sys/ioctl.h>

using namespace culkan;
using namespace culkan::rm;
using namespace test;

namespace {

// Vulkan and CUDA share a context, so the backend looks at as many of their calls as it ever does.
struct Program {
    Program() { check(); }
    ~Program() { check(); }

    void check() const {
        CHECK_EQ(process.status().sharing, CULKAN_ACTIVE);
        CHECK_EQ(process.status().channels, 8u);
        CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
    }

    Process                          process{with_quota(20)};
    FakeVulkan                       vulkan{process};
    FakeVulkan::Device               device = vulkan.create_device();
    FakeCuda                         cuda{process};
    FakeCuda::Context                context   = cuda.create_context();
    const std::vector<FakeLibrary *> libraries = {&vulkan, &cuda};
};

// The calls to RM that the backend looks at, and how large their smallest structure is.
struct Call {
    unsigned number;
    size_t   size;
};
constexpr Call kCallsToRm[] = {
    {FreeArgs::kNumber, sizeof(FreeArgs)},
    {ControlArgs::kNumber, sizeof(ControlArgs)},
    {CreateArgs::kNumber, sizeof(CreateArgs)},
    {AllocateMemoryArgs::kNumber, sizeof(AllocateMemoryArgs)},
    {MapOnGpuArgs::kNumber, sizeof(MapOnGpuArgsBefore580)},
    {WrappedArgs::kNumber, sizeof(WrappedArgs)},
};

constexpr unsigned long request_for(unsigned number, size_t size) {
    return _IOC(_IOC_READ | _IOC_WRITE, 'F', number, size);
}

} // namespace

TEST(calls_without_arguments_pass_through) {
    Program   program;
    const int uvm = program.process.kernel.open_for_program(kUvmPath);
    for (FakeLibrary *library : program.libraries) {
        for (const auto &[number, size] : kCallsToRm) {
            CHECK_EQ(library->call(library->file(), request_for(number, size), nullptr), -1);
            WrappedArgs wrapped{number, static_cast<uint32_t>(size), nullptr};
            CHECK_EQ(library->call_rm(wrapped), -1);
        }
        for (const unsigned long request :
             {RegisterAddressSpaceArgs::kRequest, UnregisterAddressSpaceArgs::kRequest})
            CHECK_EQ(library->call(uvm, request, nullptr), -1);
    }
}

TEST(calls_with_too_few_arguments_pass_through) {
    Program program;
    for (FakeLibrary *library : program.libraries) {
        for (const auto &[number, needed] : kCallsToRm) {
            for (size_t size = 1; size < needed; size++) {
                const auto memory = std::make_unique<char[]>(size);
                CHECK_EQ(library->call(library->file(), request_for(number, size), memory.get()), -1);
                WrappedArgs wrapped{number, static_cast<uint32_t>(size), memory.get()};
                CHECK_EQ(library->call_rm(wrapped), -1);
            }
        }
    }
}

TEST(a_wrapped_call_in_a_wrapped_call_passes_through) {
    Program     program;
    CreateArgs  args{};
    WrappedArgs inner{CreateArgs::kNumber, sizeof args, &args};
    WrappedArgs outer{WrappedArgs::kNumber, sizeof inner, &inner};
    CHECK_EQ(program.cuda.call_rm(outer), -1);
}

TEST(the_driver_decides_about_objects_without_enough_parameters) {
    Program program;
    for (FakeLibrary *library : program.libraries) {
        const bool   is_cuda = library == &program.cuda;
        const Handle device  = is_cuda ? 0x5c000002 : 0xbeef0003;
        const Handle group   = is_cuda ? program.context.group : program.device.group;
        for (const auto &[parent, type] : {std::pair{library->client(), kDevice},
                                           {device, kChannelGroup},
                                           {group, kSubcontext},
                                           {group, 0xc56fu}}) {
            CHECK_EQ(library->create(parent, 0x1234, type), false);

            const auto memory = std::make_unique<char[]>(3);
            CreateArgs args{};
            args.client          = library->client();
            args.parent          = parent;
            args.object          = 0x1234;
            args.type            = type;
            args.parameters      = memory.get();
            args.parameters_size = 3;
            CHECK_EQ(library->call_rm(args), 0);
            CHECK(args.status != 0);
        }
    }
}

TEST(the_driver_decides_about_commands_without_enough_parameters) {
    Program    program;
    const auto memory = std::make_unique<char[]>(1);
    for (const uint32_t command : {kSetDepthCulling, kSetInterruption, kScheduleGroup}) {
        CHECK_EQ(program.vulkan.command(0xbeef0004, command), false);
        CHECK_EQ(program.vulkan.command(0xbeef0004, command, memory.get(), 1), false);
        CHECK_EQ(program.cuda.command(program.context.group, command), false);
        CHECK_EQ(program.cuda.command(program.context.group, command, memory.get(), 1), false);
    }
}

TEST(unknown_calls_pass_through) {
    Program program;
    char    memory[256] = {};
    for (unsigned long request = 0; request < 0x10000; request += 13) {
        const bool is_known = _IOC_TYPE(request) == 'F' && _IOC_NR(request) >= FreeArgs::kNumber;
        if (is_known) continue;
        for (FakeLibrary *library : program.libraries)
            CHECK_EQ(library->call(library->file(), request, memory), -1);
    }
}

// The requests of nvidia-uvm are small numbers, which mean something else for other files.
TEST(the_same_request_to_another_file_means_something_else) {
    Program    program;
    const int  other  = program.process.kernel.open_for_program(FakeKernel::kOtherDevice);
    const auto memory = std::make_unique<char[]>(1);
    for (const unsigned long request :
         {RegisterAddressSpaceArgs::kRequest, UnregisterAddressSpaceArgs::kRequest})
        CHECK_EQ(program.cuda.call(other, request, memory.get()), 0);
}

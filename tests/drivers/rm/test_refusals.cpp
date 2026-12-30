// What happens when the driver refuses something.
#include "fake_programs.h"
#include "log_capture.h"
#include "test.h"

using namespace culkan;
using namespace culkan::rm;
using namespace test;

namespace {

// Refuses the first `times` calls of one kind.
FakeKernel::Refusal refuse(unsigned long number, uint32_t subject, int times = 1) {
    return [=, count = 0](unsigned long called, uint32_t about) mutable {
        return called == number && about == subject && count++ < times;
    };
}

// Makes the nth of Culkan's own calls fail, from when it is given to the kernel. The driver never
// refuses to free something.
class NthFails {
public:
    NthFails(FakeKernel &kernel, int n) : kernel_(kernel), n_(n) {
        kernel.refuse = [this](unsigned long number, uint32_t) {
            return number != FreeArgs::kNumber && number != FreeRangeArgs::kRequest && ++calls_ == n_;
        };
    }
    ~NthFails() { kernel_.refuse = nullptr; }

    bool has_failed() const { return calls_ >= n_; }
    int  calls() const { return calls_; } // without those that free something

private:
    FakeKernel &kernel_;
    const int   n_;
    int         calls_ = 0;
};

} // namespace

// ---- Sharing ----

void check_every_step_of_joining(bool refusals_are_errors) {
    int  n      = 0;
    bool failed = true;
    while (failed) {
        Process process;
        process.kernel.refusals_are_errors = refusals_are_errors;
        FakeVulkan vulkan(process);
        const auto device = vulkan.create_device();
        FakeCuda   cuda(process);
        FakeCuda::Context context;
        {
            NthFails nth(process.kernel, ++n);
            context = cuda.create_group();
            failed  = nth.has_failed();
            CHECK_EQ(nth.calls(), failed ? n : n - 1); // Nothing follows after a refusal.
        }
        cuda.create_channels(context);
        CHECK(context.works);
        CHECK_EQ(process.kernel.shared_channels(), failed ? 0 : 8);
        CHECK_EQ(process.status().sharing, failed ? CULKAN_INACTIVE : CULKAN_ACTIVE);
        CHECK_EQ(process.status().sharing_reason, failed ? CULKAN_DRIVER_REFUSED : CULKAN_NO_REASON);

        cuda.destroy_context(context);
        CHECK_EQ(process.status().sharing, CULKAN_WAITING);
        CHECK_EQ(process.kernel.leftovers_for_cuda(), "");
        vulkan.destroy_device(device);
    }
    CHECK_EQ(n - 1, 4); // Two handles, a range of addresses and a mapping can be refused.
}

TEST(cuda_runs_on_its_own_if_any_step_of_joining_fails) {
    check_every_step_of_joining(false);
    check_every_step_of_joining(true);
}

TEST(cuda_runs_on_its_own_if_the_driver_refuses_its_subcontext_beside_graphics) {
    Process    process;
    LogCapture log(LogLevel::Error);
    FakeVulkan vulkan(process);
    vulkan.create_device();
    FakeCuda cuda(process);
    process.kernel.refuse_program = refuse(CreateArgs::kNumber, kSubcontext);
    auto context                  = cuda.create_context();
    CHECK(context.works);
    CHECK_EQ(process.kernel.shared_channels(), 0);
    CHECK_EQ(process.status().sharing_reason, CULKAN_DRIVER_REFUSED);
    CHECK(log.contains("refused CUDA's subcontext in the graphics context (status 0x1a)"));
    CHECK(log.contains("CUDA cannot join the graphics context"));

    cuda.destroy_context(context);
    CHECK_EQ(process.kernel.leftovers(), "");
}

TEST(the_program_does_not_notice_an_attempt_that_has_failed) {
    Process    process;
    FakeVulkan vulkan(process);
    vulkan.create_device();
    FakeCuda cuda(process);
    process.kernel.refusals_are_errors = true;
    process.kernel.refuse_program      = refuse(CreateArgs::kNumber, kSubcontext);
    CHECK(cuda.create_context().works); // This also checks errno after every call.
    CHECK_EQ(process.status().sharing_reason, CULKAN_DRIVER_REFUSED);
}

TEST(cuda_gets_the_error_if_its_own_group_refuses_the_subcontext_too) {
    Process    process;
    FakeVulkan vulkan(process);
    vulkan.create_device();
    FakeCuda cuda(process);
    process.kernel.refuse_program = refuse(CreateArgs::kNumber, kSubcontext, 2);
    auto context                  = cuda.create_context();
    CHECK_EQ(context.works, false);
    cuda.destroy_context(context);
    CHECK_EQ(process.kernel.leftovers(), "");

    CHECK(cuda.create_context().works);
    CHECK_EQ(process.status().sharing, CULKAN_ACTIVE);
}

TEST(cuda_gets_the_error_if_the_driver_refuses_a_channel) {
    Process    process;
    FakeVulkan vulkan(process);
    vulkan.create_device();
    FakeCuda cuda(process);
    auto     context              = cuda.create_group();
    process.kernel.refuse_program = refuse(CreateArgs::kNumber, 0xc56f);
    cuda.create_channels(context);
    CHECK_EQ(context.works, false);
    CHECK_EQ(process.status().channels, 0u);
    cuda.destroy_context(context);
    CHECK_EQ(process.kernel.leftovers_for_cuda(), "");
}

TEST(cuda_gets_the_error_if_one_of_its_channels_does_not_start) {
    Process    process;
    FakeVulkan vulkan(process);
    vulkan.create_device();
    FakeCuda cuda(process);
    auto     context      = cuda.create_group();
    process.kernel.refuse = refuse(ControlArgs::kNumber, kScheduleChannel);
    cuda.create_channels(context);
    CHECK_EQ(context.works, false);
    CHECK_EQ(process.kernel.shared_channels(), 7); // It has tried them all.
    cuda.destroy_context(context);
    CHECK_EQ(process.kernel.leftovers_for_cuda(), "");
}

TEST(a_context_that_the_driver_refuses_does_not_count) {
    Process  process;
    FakeCuda cuda(process);
    process.kernel.refuse_program = refuse(CreateArgs::kNumber, kChannelGroup);
    CHECK_EQ(cuda.create_context().works, false);
    CHECK_EQ(process.session.uses_gpu(), false);
}

TEST(cuda_does_not_join_if_its_address_space_is_not_registered) {
    Process    process;
    LogCapture log(LogLevel::Error);
    FakeVulkan vulkan(process);
    vulkan.create_device();
    FakeCuda               cuda(process);
    ChannelGroupParameters for_group{0, 0, 0, kGraphicsEngine, 0};
    SubcontextParameters   for_subcontext{0x5c000007, 1, 0};
    CHECK(cuda.create(0x5c000002, 0x5c000012, kChannelGroup, &for_group, sizeof for_group));
    CHECK(cuda.create(0x5c000012, 0x5c000013, kSubcontext, &for_subcontext, sizeof for_subcontext));
    CHECK_EQ(process.status().sharing_reason, CULKAN_DRIVER_REFUSED);
    CHECK(log.contains("CUDA has not registered its address space"));
}

TEST(a_gpu_that_does_not_describe_itself_is_left_alone) {
    for (const uint32_t question : {kGetChip, kGetGpcs, kGetTpcs}) {
        Process process(with_quota(20));
        process.kernel.refuse = refuse(ControlArgs::kNumber, question);
        FakeVulkan vulkan(process);
        const auto device = vulkan.create_device();
        FakeCuda   cuda(process);
        CHECK(cuda.create_context().works);
        CHECK_EQ(process.status().sharing_reason, CULKAN_UNKNOWN_GPU);
        CHECK_EQ(process.status().partition_reason, CULKAN_UNKNOWN_GPU);
        CHECK_EQ(vulkan.context(device).saves_depth_culling, true);
        CHECK_EQ(process.kernel.leftovers(), "");
    }
}

// ---- Culkan's own channel ----

void check_every_step_of_opening(bool refusals_are_errors) {
    int  n      = 0;
    bool failed = true;
    while (failed) {
        Process process;
        process.kernel.refusals_are_errors = refusals_are_errors;
        FakeVulkan vulkan(process);
        const auto device = vulkan.create_device();
        {
            NthFails nth(process.kernel, ++n);
            process.session.set_quota(20);
            process.kernel.run_gpu();
            failed = nth.has_failed();
        }
        CHECK_EQ(process.status().partition, failed ? CULKAN_INACTIVE : CULKAN_ACTIVE);
        CHECK_EQ(process.status().partition_reason, failed ? CULKAN_DRIVER_REFUSED : CULKAN_NO_REASON);
        if (failed) CHECK_EQ(process.kernel.leftovers(), "");

        // Nobody tries again in this context, but the next one gets a new chance.
        const size_t calls = process.kernel.own_calls.size();
        vulkan.allocate_memory();
        process.session.set_quota(30);
        CHECK_EQ(process.kernel.own_calls.size(), calls);
        vulkan.destroy_device(device);
        CHECK_EQ(process.kernel.leftovers(), "");
        vulkan.create_device();
        vulkan.allocate_memory();
        CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
    }
    CHECK_EQ(n - 1, 17);
}

TEST(vulkan_works_if_any_step_of_opening_the_own_channel_fails) {
    check_every_step_of_opening(false);
    check_every_step_of_opening(true);
}

TEST(a_refusal_is_in_the_log) {
    Process    process;
    LogCapture log(LogLevel::Error);
    FakeVulkan vulkan(process);
    vulkan.create_device();
    process.kernel.refuse = refuse(CreateArgs::kNumber, kSystemMemory);
    process.session.set_quota(20);
    CHECK_EQ(log.text(), "culkan: NVIDIA's driver refused to allocate memory (status 0x1a)\n"
                         "culkan: Culkan has no channel in the graphics context 0xcef80002, so the mode "
                         "and the quota have no effect\n");
}

TEST(partitioning_is_inactive_if_it_fails_in_one_of_several_contexts) {
    Process    process(with_quota(20));
    FakeVulkan vulkan(process);
    vulkan.create_device();
    vulkan.allocate_memory();
    CHECK_EQ(process.status().partition, CULKAN_ACTIVE);

    process.kernel.refuse = refuse(CreateArgs::kNumber, kSystemMemory);
    const auto second     = vulkan.create_device();
    CHECK_EQ(process.status().partition, CULKAN_INACTIVE);
    CHECK_EQ(process.status().partition_reason, CULKAN_DRIVER_REFUSED);
    vulkan.destroy_device(second);
    CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
}

TEST(a_doorbell_that_vulkan_does_not_have_cannot_be_copied) {
    Process    process(with_quota(20));
    LogCapture log(LogLevel::Error);
    FakeVulkan vulkan(process, 0, false);
    vulkan.create_device();
    CHECK(log.contains("does not use a doorbell object"));
    CHECK_EQ(process.status().partition_reason, CULKAN_DRIVER_REFUSED);
    CHECK_EQ(process.kernel.leftovers(), "");
}

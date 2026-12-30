// The stand-in for the kernel only accepts what the real driver of that version would accept: every
// structure has to have exactly the size and the fields that it had there.
#include "fake_programs.h"
#include "log_capture.h"
#include "test.h"

#include <algorithm>

using namespace culkan;
using namespace culkan::rm;
using namespace test;

namespace {

// A process with another version of the driver.
struct WithDriver : Process {
    explicit WithDriver(const Version &version) : Process(with_quota(20)) {
        kernel.version = version;
        start();
    }
    explicit WithDriver(const char *told_version) : Process(with_quota(20)) {
        kernel.told_version = told_version;
        start();
    }
    explicit WithDriver(const decltype(FakeKernel::refuse) &refuse) : Process(with_quota(20)) {
        kernel.refuse = refuse;
        start();
    }
};

void check_that_nothing_changes(Process &process) {
    FakeVulkan vulkan(process);
    auto device = vulkan.create_device();
    vulkan.start_queue(device);
    FakeCuda cuda(process);
    auto     context = cuda.create_context();
    CHECK(context.works);
    CHECK_EQ(process.kernel.shared_channels(), 0);
    CHECK_EQ(vulkan.context(device).saves_depth_culling, true);
    CHECK(vulkan.context(device).commands.empty());
    CHECK_EQ(process.kernel.leftovers(), "");

    CHECK_EQ(process.status().sharing, CULKAN_INACTIVE);
    CHECK_EQ(process.status().sharing_reason, CULKAN_UNKNOWN_DRIVER);
    CHECK_EQ(process.status().partition, CULKAN_INACTIVE);
    CHECK_EQ(process.status().partition_reason, CULKAN_UNKNOWN_DRIVER);
    cuda.destroy_context(context);
    vulkan.destroy_device(device);
}

} // namespace

TEST(everything_works_with_every_supported_driver) {
    // The first and the last version before and after each change of a structure.
    for (const Version &version : {Version{535, 43, 2}, {535, 98, 0}, {545, 29, 6}, {550, 40, 7},
                                   {550, 40, 53}, {570, 211, 1}, {575, 51, 2}, {575, 64, 5},
                                   {580, 65, 6}, {580, 159, 3}, {590, 44, 1}, {610, 43, 2}}) {
        LogCapture log(LogLevel::Error);
        WithDriver process(version);
        FakeVulkan vulkan(process);
        auto device = vulkan.create_device();
        vulkan.start_queue(device);
        FakeCuda cuda(process);
        auto     context = cuda.create_context();
        CHECK(context.works);
        CHECK_EQ(process.kernel.shared_channels(), 8);
        CHECK_EQ(process.status().sharing, CULKAN_ACTIVE);
        CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
        CHECK_EQ(vulkan.context(device).quota, 20u);

        cuda.destroy_context(context);
        vulkan.destroy_device(device);
        CHECK_EQ(process.kernel.leftovers(), "");
        CHECK_EQ(log.text(), "");
    }
}

TEST(a_newer_driver_is_treated_like_the_newest_known_one) {
    LogCapture log(LogLevel::Info);
    WithDriver process(Version{620, 10});
    FakeVulkan vulkan(process);
    vulkan.create_device();
    FakeCuda cuda(process);
    CHECK(cuda.create_context().works);
    CHECK_EQ(process.kernel.shared_channels(), 8);

    const std::string text = log.text();
    const std::string line = "culkan: version 620 of NVIDIA's driver is new to Culkan, which treats "
                             "it like 610\n";
    CHECK(text.find(line) != std::string::npos);
    CHECK_EQ(text.find(line), text.rfind(line)); // It says so once.
}

TEST(nvidia_uvm_may_have_added_fields_to_its_structures) {
    for (const bool refuses : {false, true}) {
        WithDriver process(Version{620, 10});
        process.kernel.uvm_has_new_fields = true;
        if (refuses)
            process.kernel.refuse = [](unsigned long number, uint32_t) {
                return number == MapIntoRangeArgs::kRequest;
            };
        FakeVulkan vulkan(process);
        vulkan.create_device();
        FakeCuda cuda(process);
        auto     context = cuda.create_context();
        CHECK(context.works);
        CHECK_EQ(process.kernel.shared_channels(), refuses ? 0 : 8); // An error is not overlooked.
        cuda.destroy_context(context);
        CHECK_EQ(process.kernel.leftovers_for_cuda(), "");
    }
}

TEST(a_version_can_have_two_parts) {
    WithDriver process("610.43");
    FakeVulkan vulkan(process);
    vulkan.create_device();
    CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
}

TEST(a_later_release_of_the_newest_known_driver_is_nothing_special) {
    LogCapture log(LogLevel::Info);
    WithDriver process(Version{610, 57, 4});
    FakeVulkan vulkan(process);
    vulkan.create_device();
    CHECK_EQ(log.contains("is new to Culkan"), false);
}

TEST(nothing_changes_with_a_driver_that_is_too_old) {
    LogCapture log(LogLevel::Error);
    WithDriver process(Version{530, 41, 3});
    check_that_nothing_changes(process);
    CHECK_EQ(log.text(), "culkan: version 530 of NVIDIA's driver is too old for Culkan, which needs "
                         "535 or later\n");
}

TEST(nothing_changes_if_the_driver_does_not_tell_its_version) {
    for (const char *answer : {"", "unknown", "610"}) {
        LogCapture log(LogLevel::Error);
        WithDriver process(answer);
        check_that_nothing_changes(process);
        CHECK_EQ(log.text(), "culkan: NVIDIA's driver does not tell its version, so Culkan leaves "
                             "it alone\n");
    }
    for (const unsigned long refused : {FakeKernel::kOpenDevice, 0ul + AskVersionArgs::kNumber}) {
        WithDriver process([=](unsigned long number, uint32_t) { return number == refused; });
        check_that_nothing_changes(process);
    }
}

// The device files can appear as late as when Vulkan starts, for example after the computer has started.
TEST(the_driver_does_not_have_to_be_there_at_the_start) {
    WithDriver process([](unsigned long number, uint32_t) { return number == FakeKernel::kOpenDevice; });
    CHECK_EQ(process.kernel.environment_variable("__GL_B9397F2F"), "0");

    process.kernel.refuse = nullptr;
    FakeVulkan vulkan(process);
    auto device = vulkan.create_device();
    vulkan.start_queue(device);
    CHECK_EQ(process.status().partition, CULKAN_ACTIVE);
    CHECK_EQ(vulkan.context(device).mode, CULKAN_INTER_SM);
    CHECK_EQ(vulkan.context(device).quota, 20u);
}

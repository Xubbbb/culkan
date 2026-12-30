// CUDA and Vulkan can start and end in many orders. While Culkan was being developed, many of these have kept CUDA from
// sharing, or have crashed the GPU.
#include "cuda_context.h"
#include "status.h"
#include "test.h"
#include "vulkan_device.h"

#include <chrono>
#include <functional>
#include <latch>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

using test::Cuda;
using test::expect_active;
using test::Vulkan;

namespace {

// Both use the GPU at the same time.
void work(Vulkan &vulkan, Cuda &cuda) {
    cuda.clear_memory();
    cuda.start();
    vulkan.work();
    cuda.finish();
}

} // namespace

TEST(cuda_starts_after_vulkan) {
    Vulkan vulkan;
    Cuda   cuda;
    work(vulkan, cuda);
    expect_active();
}

TEST(vulkan_has_no_queue_for_async_compute) {
    Vulkan vulkan(Vulkan::Queues::Graphics);
    Cuda   cuda;
    work(vulkan, cuda);
    expect_active();
}

// CUDA cannot join then, so it runs as it would without Culkan. That must not keep later contexts from sharing.
TEST(cuda_starts_first) {
    {
        Cuda   cuda;
        Vulkan vulkan;
        work(vulkan, cuda);
        CHECK(test::status().sharing != CULKAN_ACTIVE);
    }
    Vulkan vulkan;
    Cuda   cuda;
    work(vulkan, cuda);
    expect_active();
}

// Engines do this to find out what the GPU can do.
TEST(vulkan_creates_a_device_and_destroys_it_at_once) {
    { Vulkan(); }
    Vulkan vulkan;
    Cuda   cuda;
    work(vulkan, cuda);
    expect_active();
}

TEST(both_start_again) {
    for (int i = 0; i < 3; i++) {
        Vulkan vulkan;
        Cuda   cuda;
        work(vulkan, cuda);
        expect_active();
    }
}

// When the GPU's macro engine moves from CUDA to Vulkan or back, it saves its state in a buffer of Vulkan's driver.
// Each context of CUDA needs its own mapping of this buffer.
TEST(one_cuda_context_follows_another) {
    Vulkan vulkan;
    for (int i = 0; i < 5; i++) {
        Cuda cuda;
        work(vulkan, cuda);
        expect_active();
    }
}

// The macro engine has to leave a context of CUDA before that ends. Culkan takes care of this. The test must not use
// Vulkan while the context exists, or the engine would leave it by itself.
TEST(vulkan_goes_on_after_cuda_has_ended) {
    Vulkan vulkan;
    for (int i = 0; i < 5; i++) {
        vulkan.work();
        Cuda cuda;
        cuda.clear_memory();
    }
    vulkan.work();
}

// The same the other way round: the engine must not save its state in Vulkan's memory any more after Vulkan has ended.
// Then, two contexts of CUDA use it at the same time.
TEST(cuda_goes_on_after_vulkan_has_ended) {
    std::optional<Vulkan> vulkan(std::in_place);
    Cuda                  cuda[2];
    vulkan->work();
    vulkan.reset();
    std::vector<std::jthread> threads;
    for (Cuda &context : cuda)
        threads.emplace_back([&context] {
            for (int i = 0; i < 1000; i++) context.clear_memory();
        });
}

TEST(several_cuda_contexts_share) {
    Vulkan                vulkan;
    std::unique_ptr<Cuda> cuda[4];
    for (auto &context : cuda) context = std::make_unique<Cuda>();
    for (auto &context : cuda) work(vulkan, *context);
    expect_active();

    cuda[2].reset();
    cuda[0].reset();
    for (const int left : {1, 3}) work(vulkan, *cuda[left]);
    expect_active();
}

TEST(vulkan_ends_while_cuda_works) {
    std::optional<Vulkan> vulkan(std::in_place);
    Cuda                  cuda;
    work(*vulkan, cuda);
    cuda.start();
    vulkan.reset();
    cuda.start();
    cuda.clear_memory();
    cuda.finish();

    // The context of CUDA cannot join the new device, but both have to work.
    vulkan.emplace();
    work(*vulkan, cuda);
}

TEST(one_of_two_vulkan_devices_ends) {
    for (const int leaves : {0, 1}) {
        std::unique_ptr<Vulkan> vulkan[2];
        for (auto &device : vulkan) device = std::make_unique<Vulkan>();
        std::optional<Cuda> cuda(std::in_place);
        for (auto &device : vulkan) work(*device, *cuda);

        cuda->start();
        vulkan[leaves].reset();
        Vulkan &other = *vulkan[1 - leaves];
        work(other, *cuda);
        cuda.reset();
        other.work();
        cuda.emplace();
        work(other, *cuda);
    }
}

// The first device stays, like that of a renderer. Other devices and CUDA contexts come and go in four threads.
TEST(everything_happens_at_once) {
    const auto end          = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    const auto is_time_left = [&] { return std::chrono::steady_clock::now() < end; };
    // NVIDIA's driver can hang if a thread that has used Vulkan ends while another one destroys a device. So all of
    // them stay until the last one is done.
    std::latch done(4);

    Vulkan                    vulkan;
    std::vector<std::jthread> threads;
    const auto                repeat = [&](const std::function<void()> &action) {
        threads.emplace_back([&, action] {
            while (is_time_left()) action();
            done.arrive_and_wait();
        });
    };
    for (int i = 0; i < 2; i++) {
        repeat([] { Vulkan().work(); });
        repeat([] {
            Cuda cuda;
            cuda.start();
            cuda.clear_memory();
            cuda.finish();
        });
    }
    const bool is_partitioned = test::status().partition != CULKAN_OFF;
    for (unsigned i = 0; is_time_left(); i++) {
        vulkan.work();
        if (!is_partitioned) continue;
        culkan_set_quota(1 + i % 8);
        culkan_set_cap(i % 5 == 0 ? CULKAN_CAP_ALWAYS : CULKAN_CAP_BESIDE_GRAPHICS);
        culkan_set_mode(i % 20 == 0 ? CULKAN_INTRA_SM : CULKAN_INTER_SM);
    }
}

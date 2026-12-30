// Programs make driver calls from many threads at once. The thread sanitizer notices if the backend
// does not protect something, and the stand-in for the kernel if calls come in a wrong order.
#include "fake_programs.h"
#include "test.h"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <thread>
#include <vector>

using namespace culkan;
using namespace culkan::rm;
using namespace test;

TEST(everything_can_happen_at_the_same_time) {
    constexpr int kRounds = 150;
    Process       process(with_quota(20));
    process.kernel.start_gpu();

    // In each round, two graphics engines open a device first. Then CUDA starts and ends in two other
    // threads, while the engines go on and close their devices. In every other round, they only do
    // that when both CUDA contexts are there, so these certainly share.
    const auto               waits_for_cuda = [](int round) { return round % 2 == 0; };
    std::barrier             next_step(4);
    std::atomic<int>         contexts     = 0;
    std::atomic<bool>        programs_end = false;
    std::vector<std::thread> programs;
    for (int i = 0; i < 2; i++)
        programs.emplace_back([&] {
            FakeVulkan vulkan(process);
            for (int round = 0; round < kRounds; round++) {
                auto device = vulkan.create_device({.async_queues = 2});
                next_step.arrive_and_wait();
                vulkan.start_queue(device, 0);
                while (waits_for_cuda(round) && contexts < 2 * (round + 1))
                    vulkan.free_memory(vulkan.allocate_memory());
                vulkan.start_queue(device, 1);
                vulkan.destroy_device(device);
                next_step.arrive_and_wait();
            }
            vulkan.close(vulkan.file());
        });
    for (int i = 0; i < 2; i++)
        programs.emplace_back([&] {
            FakeCuda cuda(process);
            for (int round = 0; round < kRounds; round++) {
                next_step.arrive_and_wait();
                auto first = cuda.create_context();
                CHECK(first.works);
                if (waits_for_cuda(round)) CHECK(process.status().channels >= 8);
                contexts++;
                auto second = cuda.create_context();
                CHECK(second.works);
                cuda.destroy_context(first);
                cuda.destroy_context(second);
                next_step.arrive_and_wait();
            }
            cuda.close(cuda.uvm_file());
            cuda.close(cuda.file());
        });

    // All the time, somebody changes the settings, and somebody else watches.
    std::thread user([&] {
        for (unsigned i = 0; !programs_end; i++) {
            process.session.set_quota(1 + i % 50);
            if (i % 10 == 0) process.session.set_mode(i % 20 ? CULKAN_INTRA_SM : CULKAN_INTER_SM);
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    });
    std::thread watcher([&] {
        while (!programs_end) {
            culkan_status_t status;
            process.session.status(0, &status);
            process.session.driver()->on_close(3);
            std::this_thread::yield();
        }
    });

    for (std::thread &thread : programs) thread.join();
    programs_end = true;
    user.join();
    watcher.join();
    CHECK_EQ(process.kernel.leftovers(), "");
    CHECK_EQ(process.status().sharing, CULKAN_WAITING);
    CHECK_EQ(process.status().partition, CULKAN_WAITING);
}

TEST(cuda_contexts_that_start_together_share_one_mapping) {
    Process    process;
    FakeVulkan vulkan(process);
    FakeCuda   cuda(process);
    cuda.keeps_address_spaces = true;
    for (int round = 0; round < 50; round++) {
        // In each round there is a new switch buffer, which replaces the mapping of the last one.
        const auto device = vulkan.create_device();
        process.kernel.own_calls.clear();
        std::vector<FakeCuda::Context> contexts(4);
        std::vector<std::thread>       threads;
        for (FakeCuda::Context &context : contexts)
            threads.emplace_back([&] { context = cuda.create_context(); });
        for (std::thread &thread : threads) thread.join();

        const auto &calls = process.kernel.own_calls;
        CHECK_EQ(std::count(calls.begin(), calls.end(), "map for CUDA"), 1);
        CHECK_EQ(process.kernel.shared_channels(), 32);
        CHECK_EQ(process.status().channels, 32u);
        for (FakeCuda::Context &context : contexts) {
            CHECK(context.works);
            cuda.destroy_context(context);
        }
        vulkan.destroy_device(device);
    }
    cuda.close(cuda.uvm_file());
    CHECK_EQ(process.kernel.leftovers(), "");
}

TEST(two_gpus_can_start_to_share_at_the_same_time) {
    Process process;
    process.kernel.gpus = {FakeGpu{}, second_gpu()};
    FakeVulkan vulkan(process);
    vulkan.create_device();
    vulkan.use_gpu(1);
    vulkan.create_device();
    FakeCuda                 cuda(process);
    std::vector<std::thread> threads;
    for (uint32_t gpu = 0; gpu < 2; gpu++)
        threads.emplace_back([&, gpu] {
            for (int round = 0; round < 200; round++) {
                auto context = cuda.create_context(gpu);
                CHECK(context.works);
                CHECK_EQ(process.status(gpu).sharing, CULKAN_ACTIVE);
                cuda.destroy_context(context);
            }
        });
    for (std::thread &thread : threads) thread.join();
    CHECK_EQ(process.kernel.leftovers_for_cuda(), "");
}

// Most programs have one Vulkan instance, and use it from several threads.
TEST(several_threads_can_use_the_same_vulkan_instance) {
    constexpr int kRounds = 100;
    Process       process(with_quota(20));
    FakeVulkan    vulkan(process);
    auto          device = vulkan.create_device();
    process.kernel.start_gpu(); // It complains if somebody sends while the driver changes a context.
    std::vector<std::thread> threads;
    for (int i = 0; i < 2; i++)
        threads.emplace_back([&] {
            for (int round = 0; round < kRounds; round++)
                vulkan.free_memory(vulkan.allocate_memory());
        });
    threads.emplace_back([&] {
        for (int round = 0; round < kRounds; round++)
            CHECK(vulkan.save_depth_culling(device.channels[0]));
    });
    threads.emplace_back([&] {
        for (int round = 0; round < kRounds / 5; round++)
            vulkan.destroy_device(vulkan.create_device());
    });
    for (std::thread &thread : threads) thread.join();

    while (process.status().partition != CULKAN_ACTIVE) std::this_thread::yield();
    CHECK_EQ(vulkan.context(device).quota, 20u);
    vulkan.destroy_device(device);
    CHECK_EQ(process.kernel.leftovers(), "");
}

TEST(programs_can_start_and_end_at_the_same_time) {
    for (int round = 0; round < 50; round++) {
        Process                  process(with_quota(20));
        std::barrier             start(4);
        std::vector<std::thread> threads;
        for (int i = 0; i < 2; i++) {
            threads.emplace_back([&] {
                start.arrive_and_wait();
                FakeVulkan vulkan(process);
                vulkan.create_device();
                vulkan.close(vulkan.file());
            });
            threads.emplace_back([&] {
                start.arrive_and_wait();
                FakeCuda cuda(process);
                CHECK(cuda.create_context().works);
                cuda.close(cuda.uvm_file());
                cuda.close(cuda.file());
            });
        }
        for (std::thread &thread : threads) thread.join();
        CHECK_EQ(process.kernel.leftovers(), "");
        CHECK_EQ(process.status().sharing, CULKAN_WAITING);
    }
}

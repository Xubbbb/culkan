// culkan-admin. It needs root, so these tests start it with sudo.
#include "cuda_context.h"
#include "run_program.h"
#include "status.h"
#include "test.h"
#include "vulkan_device.h"

#include <atomic>
#include <chrono>
#include <functional>
#include <string>
#include <thread>

using test::Cuda;
using test::Vulkan;

namespace {

// Keeps the GPU busy with graphics, and repeats some work of CUDA next to it, with a third of the TPCs.
struct BusyGpu {
    explicit BusyGpu(const std::function<void(Cuda &)> &work)
        : graphics([this](const std::stop_token &stop) {
              while (!stop.stop_requested()) vulkan.draw_much();
          }),
          compute([this, work](const std::stop_token &stop) {
              for (; !stop.stop_requested(); done++) work(cuda);
          }) {
        culkan_set_quota(quota);
        test::expect_active();
    }

    // How often does the work of CUDA get done in the next second?
    unsigned speed() const {
        const unsigned before = done;
        std::this_thread::sleep_for(std::chrono::seconds(1));
        return done - before;
    }

    Vulkan                vulkan;
    Cuda                  cuda;
    const unsigned        quota = test::status().tpcs / 3;
    std::atomic<unsigned> done  = 0;
    std::jthread          graphics, compute; // They come last, because they use everything else.
};

void short_kernels(Cuda &cuda) {
    cuda.start();
    cuda.finish();
}

void long_kernels(Cuda &cuda) {
    cuda.start(20, 1'000'000);
    cuda.finish();
}

// Runs the tool as root for this many seconds, or until it ends by itself.
std::string run_admin(const std::string &task, const std::string &seconds) {
    const test::Finished tool =
        test::run({"sudo", "-n", "timeout", "--foreground", "--preserve-status", "--signal=INT", seconds, CULKAN_ADMIN,
                   task, "--gpu", test::status().address});
    std::cout << tool.output;
    CHECK_EQ(tool.exit_status, 0);
    return tool.output;
}

bool says_isolated(const std::string &output, unsigned quota) {
    return test::contains(output, "graphics stays off CUDA's " + std::to_string(quota) + " TPC");
}

} // namespace

TEST(verify_sees_the_quota) {
    const BusyGpu busy(long_kernels);
    for (const unsigned quota : {busy.quota, busy.quota * 2, 1u}) {
        culkan_set_quota(quota);
        test::expect_active();
        run_admin("verify", "1");
    }
}

TEST(isolation_gives_cuda_more) {
    const BusyGpu  busy(short_kernels);
    const unsigned without = busy.speed();
    std::string    output;
    std::jthread   tool([&] { output = run_admin("isolate", "3"); });
    std::this_thread::sleep_for(std::chrono::seconds(1));
    const unsigned with = busy.speed();
    tool.join();
    std::cout << "CUDA's speed is " << without << " without isolation, and " << with << " with it\n";
    CHECK(says_isolated(output, busy.quota));
    CHECK(with > 2 * without);
}

// Each start and each end changes the isolation. This could hang the GPU if another program used it, too. Not every run
// of this test would notice that, but one of a few.
TEST(isolation_can_start_and_end_beside_another_program) {
    std::jthread other([] {
        CHECK_EQ(test::run({"env", "-u", "LD_PRELOAD", SECOND_PROGRAM}).exit_status, 0); // without Culkan
    });
    const BusyGpu busy(long_kernels);
    // The tool waits for a good moment in a turn of our program. The draws of the other one can last long, so there may
    // only be a few turns in a second. On an A800, it takes one or two seconds.
    double        seconds  = 0.2;
    int           isolated = 0;
    for (const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(8);
         std::chrono::steady_clock::now() < end;) {
        if (says_isolated(run_admin("isolate", std::to_string(seconds)), busy.quota)) isolated++;
        else seconds *= 1.5;
    }
    std::cout << "isolated " << isolated << " times, in the end within " << seconds << " s\n";
    CHECK(isolated > 0);
}

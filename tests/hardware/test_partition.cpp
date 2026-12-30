// Does the GPU do what the settings say?
#include "cuda_context.h"
#include "status.h"
#include "test.h"
#include "vulkan_device.h"

using test::Cuda;
using test::expect_active;
using test::status;
using test::Vulkan;

TEST(cuda_runs_on_as_many_tpcs_as_the_quota_says) {
    Vulkan vulkan;
    Cuda   cuda;
    if (status().sharing == CULKAN_OFF) return; // The quota does not apply to CUDA then.

    const unsigned tpcs = status().tpcs, sms_per_tpc = 2;
    CHECK_EQ(cuda.count_sms(), tpcs * sms_per_tpc); // Nothing is rendering.
    culkan_set_cap(CULKAN_CAP_ALWAYS);
    for (const unsigned wanted : {1u, 2u, tpcs / 3, tpcs / 2, tpcs}) {
        const int quota = culkan_set_quota(wanted);
        expect_active();
        CHECK_EQ(cuda.count_sms(), static_cast<unsigned>(quota) * sms_per_tpc);
    }
}

// Vulkan's driver would change to intra-SM mode when the program uses async compute. The kernel crashes the GPU context
// then, because it needs more than 47 KiB for each block.
TEST(cuda_can_use_all_shared_memory_beside_async_compute) {
    Vulkan vulkan;
    Cuda   cuda;
    vulkan.compute();
    cuda.use_shared_memory();
    vulkan.work();
}

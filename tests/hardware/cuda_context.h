// A CUDA context, and work in it whose results can be checked.
#pragma once

#include <cuda.h>

namespace test {

class Cuda {
public:
    Cuda();
    ~Cuda(); // destroys the context
    Cuda(const Cuda &)            = delete;
    Cuda &operator=(const Cuda &) = delete;

    // Starts some kernels, without waiting for them. They have two blocks for each SM of the GPU, and each block takes
    // this many clock cycles.
    void start(int kernels = 100, long long cycles = 20'000);

    // Waits for all kernels, and checks that each has done its work.
    void finish();

    // Clears a little memory. CUDA uses the GPU's macro engine for that, but not for more than about 4 KiB.
    void clear_memory();

    // Returns on how many SMs a kernel runs that has enough blocks for all of them.
    unsigned count_sms();

    // Runs a kernel that uses as much shared memory as the GPU allows, and checks its results.
    void use_shared_memory();

private:
    CUfunction kernel(const char *name) const;
    unsigned   attribute(CUdevice_attribute which) const;

    CUdevice    gpu_      = 0;
    unsigned    sms_      = 0; // that the GPU has
    CUcontext   context_  = nullptr;
    CUmodule    kernels_  = nullptr;
    CUdeviceptr numbers_  = 0; // one for each thread of the kernels that start() starts
    unsigned    launched_ = 0; // how many of these there have been
};

} // namespace test

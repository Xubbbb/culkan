#include "cuda_context.h"

#include "gpu.h"
#include "test.h"

#include <set>
#include <stdexcept>
#include <vector>

namespace test {
namespace {

constexpr unsigned kThreads = 256; // in each block

void check(CUresult result, const char *what) {
    if (result == CUDA_SUCCESS) return;
    const char *name = "unknown error";
    cuGetErrorName(result, &name);
    throw std::runtime_error(std::string("CUDA cannot ") + what + ": " + name);
}

// Runs a kernel once, and returns the number that each block has written.
template <typename... Arguments>
std::vector<unsigned> run(CUfunction kernel, unsigned blocks, unsigned threads, unsigned shared_memory,
                          Arguments... arguments) {
    const size_t size    = blocks * sizeof(unsigned);
    CUdeviceptr  results = 0;
    check(cuMemAlloc(&results, size), "allocate memory");
    check(cuMemsetD32(results, 0, blocks), "clear memory");
    void *all[] = {&results, &arguments...};
    check(cuLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, shared_memory, nullptr, all, nullptr),
          "start a kernel");

    std::vector<unsigned> copy(blocks);
    check(cuMemcpyDtoH(copy.data(), results, size), "copy the results");
    check(cuMemFree(results), "free memory");
    return copy;
}

} // namespace

Cuda::Cuda() {
    setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 1);
    check(cuInit(0), "start");
    check(cuDeviceGet(&gpu_, static_cast<int>(gpu_number())), "find the GPU");
    sms_ = attribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
#if CUDA_VERSION >= 13000
    check(cuCtxCreate(&context_, nullptr, 0, gpu_), "create a context");
#else
    check(cuCtxCreate(&context_, 0, gpu_), "create a context");
#endif
    check(cuModuleLoad(&kernels_, KERNELS), "load the kernels");
    check(cuMemAlloc(&numbers_, sms_ * 2 * kThreads * sizeof(unsigned)), "allocate memory");
    check(cuMemsetD32(numbers_, 0, sms_ * 2 * kThreads), "clear memory");
}

Cuda::~Cuda() { CHECK_EQ(cuCtxDestroy(context_), CUDA_SUCCESS); }

CUfunction Cuda::kernel(const char *name) const {
    check(cuCtxSetCurrent(context_), "use the context in this thread");
    CUfunction found = nullptr;
    check(cuModuleGetFunction(&found, kernels_, name), "find a kernel");
    return found;
}

unsigned Cuda::attribute(CUdevice_attribute which) const {
    int value = 0;
    check(cuDeviceGetAttribute(&value, which, gpu_), "describe the GPU");
    return static_cast<unsigned>(value);
}

void Cuda::start(int kernels, long long cycles) {
    const CUfunction count       = kernel("count");
    void            *arguments[] = {&numbers_, &cycles};
    for (int i = 0; i < kernels; i++, launched_++)
        check(cuLaunchKernel(count, sms_ * 2, 1, 1, kThreads, 1, 1, 0, nullptr, arguments, nullptr), "start a kernel");
}

void Cuda::finish() {
    check(cuCtxSetCurrent(context_), "use the context in this thread");
    std::vector<unsigned> numbers(sms_ * 2 * kThreads);
    check(cuMemcpyDtoH(numbers.data(), numbers_, numbers.size() * sizeof(unsigned)), "copy the results");
    CHECK(numbers == std::vector<unsigned>(numbers.size(), launched_));
}

void Cuda::clear_memory() {
    check(cuCtxSetCurrent(context_), "use the context in this thread");
    std::vector<unsigned> numbers(64);
    CUdeviceptr           memory = 0;
    check(cuMemAlloc(&memory, numbers.size() * sizeof(unsigned)), "allocate memory");
    check(cuMemsetD32(memory, 7, numbers.size()), "clear memory");
    check(cuMemcpyDtoH(numbers.data(), memory, numbers.size() * sizeof(unsigned)), "copy the results");
    check(cuMemFree(memory), "free memory");
    CHECK(numbers == std::vector<unsigned>(numbers.size(), 7));
}

unsigned Cuda::count_sms() {
    const std::vector<unsigned> sms = run(kernel("find_sm"), sms_ * 8, 1024, 0);
    return static_cast<unsigned>(std::set(sms.begin(), sms.end()).size());
}

void Cuda::use_shared_memory() {
    const unsigned   bytes = attribute(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN);
    const CUfunction add   = kernel("add_shared_memory");
    check(cuFuncSetAttribute(add, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, static_cast<int>(bytes)),
          "ask for shared memory");

    const unsigned blocks = sms_ * 8, size = bytes / sizeof(unsigned);
    const unsigned sum = size * (size - 1) / 2; // of the numbers from 0 to size - 1
    CHECK(run(add, blocks, kThreads, bytes, size) == std::vector<unsigned>(blocks, sum));
}

} // namespace test

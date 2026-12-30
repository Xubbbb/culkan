// The CUDA kernels of the hardware tests.

static __device__ void wait(long long cycles) {
    for (const long long start = clock64(); clock64() - start < cycles;) {}
}

// Adds 1 to one number for each thread, so the numbers tell how many of these kernels have run.
extern "C" __global__ void count(unsigned *numbers, long long cycles) {
    wait(cycles);
    numbers[blockIdx.x * blockDim.x + threadIdx.x]++;
}

// Writes down on which SM each block runs. A block takes a while, so that they spread over all SMs that they may use.
extern "C" __global__ void find_sm(unsigned *sms) {
    unsigned sm;
    asm("mov.u32 %0, %%smid;" : "=r"(sm));
    wait(500'000);
    sms[blockIdx.x] = sm;
}

// Fills the shared memory with the numbers from 0 to `size` - 1. Then each thread adds up some of another one.
extern "C" __global__ void add_shared_memory(unsigned *sums, unsigned size) {
    extern __shared__ unsigned numbers[];
    for (unsigned i = threadIdx.x; i < size; i += blockDim.x) numbers[i] = i;
    __syncthreads();
    unsigned sum = 0;
    for (unsigned i = (threadIdx.x + 1) % blockDim.x; i < size; i += blockDim.x) sum += numbers[i];
    atomicAdd(&sums[blockIdx.x], sum);
}

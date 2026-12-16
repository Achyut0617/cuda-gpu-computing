// Sum of 32M floats, three ways, each faster than the last.
//
//   v1  interleaved addressing: `tid % (2*s)` leaves most threads of a warp
//       idle (divergence) and the modulo is slow.
//   v2  sequential addressing: active threads stay packed at the front, so
//       whole warps retire together and shared-memory reads don't conflict.
//   v3  grid-stride + warp shuffle: each thread sums many elements in a
//       register first, then a warp reduces with __shfl_down_sync, with no
//       shared memory or __syncthreads() inside the warp.
//   cub  cub::DeviceReduce::Sum from NVIDIA's CCCL, shipped with the CUDA
//       Toolkit: the library baseline the hand-written versions are
//       measured against.
//
// Every version writes one partial sum per block; the partials are reduced
// with v3 until one value is left. The result is checked against a CPU sum
// in double precision.
#include <cub/device/device_reduce.cuh>

#include "common.cuh"

constexpr int kBlock = 256;

__global__ void reduce_v1_interleaved(const float* in, float* out, int n) {
    __shared__ float s[kBlock];
    unsigned tid = threadIdx.x;
    unsigned i = blockIdx.x * blockDim.x + tid;
    s[tid] = (i < n) ? in[i] : 0.f;
    __syncthreads();
    for (unsigned stride = 1; stride < blockDim.x; stride *= 2) {
        if (tid % (2 * stride) == 0) s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}

__global__ void reduce_v2_sequential(const float* in, float* out, int n) {
    __shared__ float s[kBlock];
    unsigned tid = threadIdx.x;
    unsigned i = blockIdx.x * blockDim.x + tid;
    s[tid] = (i < n) ? in[i] : 0.f;
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}

__global__ void reduce_v3_shuffle(const float* in, float* out, int n) {
    __shared__ float warp_partials[kBlock / 32];
    float v = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x)
        v += in[i];
    v = warp_sum(v);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) warp_partials[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < blockDim.x / 32) ? warp_partials[lane] : 0.f;
        v = warp_sum(v);
        if (lane == 0) out[blockIdx.x] = v;
    }
}

// Reduces n partial sums in `a` to one value, ping-ponging between a and b.
// Returns the buffer that holds the result in element 0.
static float* finish(float* a, float* b, int n) {
    while (n > 1) {
        int blocks = (n + kBlock - 1) / kBlock;
        if (blocks > 1024) blocks = 1024;
        reduce_v3_shuffle<<<blocks, kBlock>>>(a, b, n);
        std::swap(a, b);
        n = blocks;
    }
    return a;
}

int main(int argc, char** argv) {
    const int n = (argc > 1) ? std::atoi(argv[1]) : (1 << 25);
    print_device();
    std::printf("reduction: sum of %d floats (%.0f MB)\n", n, n * 4.0 / 1e6);

    std::vector<float> h(n);
    Rng rng(42);
    double ref = 0.0;
    for (int i = 0; i < n; ++i) { h[i] = rng.uniform(0.f, 1.f); ref += h[i]; }

    float *d_in, *d_a, *d_b;
    const int max_blocks = (n + kBlock - 1) / kBlock;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_a, max_blocks * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, max_blocks * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const int v3_blocks = sms * 8;

    struct Variant { const char* name; int blocks; void (*k)(const float*, float*, int); };
    Variant variants[] = {
        {"v1 interleaved (divergent)", max_blocks, reduce_v1_interleaved},
        {"v2 sequential addressing", max_blocks, reduce_v2_sequential},
        {"v3 grid-stride + shuffle", v3_blocks, reduce_v3_shuffle},
    };

    bool all_ok = true;
    for (const auto& v : variants) {
        float* result = nullptr;
        float ms = time_ms([&] {
            v.k<<<v.blocks, kBlock>>>(d_in, d_a, n);
            result = finish(d_a, d_b, v.blocks);
        });
        CUDA_CHECK_LAUNCH();
        float got = 0.f;
        CUDA_CHECK(cudaMemcpy(&got, result, sizeof(float), cudaMemcpyDeviceToHost));
        double rel = std::fabs(got - ref) / ref;
        bool ok = rel < 1e-4;
        all_ok &= ok;
        print_row(v.name, ms, n * 4.0 / ms / 1e6, "GB/s", ok);
        if (!ok) std::printf("    got %.3f, expected %.3f (rel err %.2e)\n", got, ref, rel);
    }

    // Library baseline. CUB first reports how much scratch memory it needs,
    // which is allocated once outside the timed loop.
    {
        size_t temp_bytes = 0;
        CUDA_CHECK(cub::DeviceReduce::Sum(nullptr, temp_bytes, d_in, d_a, n));
        void* d_temp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_temp, temp_bytes));
        float ms = time_ms([&] {
            CUDA_CHECK(cub::DeviceReduce::Sum(d_temp, temp_bytes, d_in, d_a, n));
        });
        float got = 0.f;
        CUDA_CHECK(cudaMemcpy(&got, d_a, sizeof(float), cudaMemcpyDeviceToHost));
        double rel = std::fabs(got - ref) / ref;
        bool ok = rel < 1e-4;
        all_ok &= ok;
        print_row("cub::DeviceReduce::Sum", ms, n * 4.0 / ms / 1e6, "GB/s", ok);
        CUDA_CHECK(cudaFree(d_temp));
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    return all_ok ? 0 : 1;
}

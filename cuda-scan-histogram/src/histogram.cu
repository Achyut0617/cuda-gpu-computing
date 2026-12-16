// 256-bin histogram of 64M bytes (think: pixel intensities), each version run
// on two inputs: uniform bytes, and skewed bytes where 90% of values fall in
// 4 bins. The skewed input shows what atomic contention costs.
//
//   global atomics   every thread atomicAdd()s straight into the 256 global
//                    counters. Many threads hit the same counter at once, and
//                    on the skewed input they mostly wait.
//   shared private   each block counts into its own 256 counters in shared
//                    memory (fast atomics, contention only inside the block),
//                    then adds them to the global histogram once: 256 global
//                    atomics per block instead of one per byte. Threads read 4
//                    bytes at a time as one 32-bit word.
//   cub              cub::DeviceHistogram::HistogramEven, the library baseline.
//
// Counts are integers, so the result must match the CPU exactly.
#include <cub/device/device_histogram.cuh>

#include "common.cuh"

constexpr int kBins = 256;
constexpr int kBlock = 256;

__global__ void hist_global_atomics(const unsigned char* data, int n, unsigned* hist) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        atomicAdd(&hist[data[i]], 1u);
}

// n must be a multiple of 4: the data is read as 32-bit words.
__global__ void hist_shared_private(const unsigned char* data, int n, unsigned* hist) {
    __shared__ unsigned local[kBins];
    for (int b = threadIdx.x; b < kBins; b += blockDim.x) local[b] = 0;
    __syncthreads();

    const unsigned* words = reinterpret_cast<const unsigned*>(data);
    const int n_words = n / 4;
    for (int w = blockIdx.x * blockDim.x + threadIdx.x; w < n_words; w += blockDim.x * gridDim.x) {
        const unsigned v = words[w];
        atomicAdd(&local[v & 0xffu], 1u);
        atomicAdd(&local[(v >> 8) & 0xffu], 1u);
        atomicAdd(&local[(v >> 16) & 0xffu], 1u);
        atomicAdd(&local[v >> 24], 1u);
    }
    __syncthreads();

    for (int b = threadIdx.x; b < kBins; b += blockDim.x)
        if (local[b]) atomicAdd(&hist[b], local[b]);
}

struct Variant {
    const char* name;
    void (*kernel)(const unsigned char*, int, unsigned*);
};

int main(int argc, char** argv) {
    const int n = (argc > 1) ? std::atoi(argv[1]) : (1 << 26);
    if (n <= 0 || n % 4 != 0) { std::fprintf(stderr, "n must be a positive multiple of 4\n"); return 2; }
    print_device();
    std::printf("histogram: %d bins over %d bytes (%.0f MB)\n", kBins, n, n / 1e6);

    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const int blocks = sms * 8;  // grid-stride loops: enough blocks to fill the GPU

    const Variant variants[] = {
        {"global atomics", hist_global_atomics},
        {"shared-memory private", hist_shared_private},
    };

    unsigned char* d_data;
    unsigned* d_hist;
    CUDA_CHECK(cudaMalloc(&d_data, n));
    CUDA_CHECK(cudaMalloc(&d_hist, kBins * sizeof(unsigned)));

    bool all_ok = true;
    for (int skewed = 0; skewed < 2; ++skewed) {
        std::vector<unsigned char> h(n);
        Rng rng(skewed ? 99 : 5);
        for (auto& x : h)
            x = (skewed && rng.range(0, 9) != 0) ? static_cast<unsigned char>(rng.range(100, 103))
                                                 : static_cast<unsigned char>(rng.range(0, 255));
        std::vector<unsigned> ref(kBins, 0), got(kBins);
        for (unsigned char x : h) ++ref[x];
        CUDA_CHECK(cudaMemcpy(d_data, h.data(), n, cudaMemcpyHostToDevice));
        std::printf("%s input\n", skewed ? "skewed (90%% in 4 bins)" : "uniform");

        for (const auto& v : variants) {
            float ms = time_ms([&] {
                CUDA_CHECK(cudaMemsetAsync(d_hist, 0, kBins * sizeof(unsigned)));
                v.kernel<<<blocks, kBlock>>>(d_data, n, d_hist);
            });
            CUDA_CHECK(cudaMemcpy(got.data(), d_hist, kBins * sizeof(unsigned), cudaMemcpyDeviceToHost));
            bool ok = (got == ref);
            all_ok &= ok;
            print_row(v.name, ms, n / ms / 1e6, "GB/s", ok);
        }

        // 257 level boundaries 0, 1, ..., 256 give one bin per byte value.
        size_t temp_bytes = 0;
        CUDA_CHECK(cub::DeviceHistogram::HistogramEven(nullptr, temp_bytes, d_data, d_hist,
                                                       kBins + 1, 0, kBins, n));
        void* d_temp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_temp, temp_bytes));
        float ms = time_ms([&] {
            CUDA_CHECK(cub::DeviceHistogram::HistogramEven(d_temp, temp_bytes, d_data, d_hist,
                                                           kBins + 1, 0, kBins, n));
        });
        CUDA_CHECK(cudaMemcpy(got.data(), d_hist, kBins * sizeof(unsigned), cudaMemcpyDeviceToHost));
        bool ok = (got == ref);
        all_ok &= ok;
        print_row("cub::DeviceHistogram", ms, n / ms / 1e6, "GB/s", ok);
        CUDA_CHECK(cudaFree(d_temp));
    }

    CUDA_CHECK(cudaFree(d_data));
    CUDA_CHECK(cudaFree(d_hist));
    return all_ok ? 0 : 1;
}

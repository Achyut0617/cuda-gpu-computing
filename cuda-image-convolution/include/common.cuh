// Shared helpers for the kernel benchmarks: error checks, GPU timing, a
// deterministic random generator and a small result printer.
#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",               \
                         cudaGetErrorName(err__), __FILE__, __LINE__,          \
                         cudaGetErrorString(err__));                           \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

// Checks the last kernel launch and waits for it, so errors point at the
// kernel that caused them.
#define CUDA_CHECK_LAUNCH()                                                    \
    do {                                                                       \
        CUDA_CHECK(cudaGetLastError());                                        \
        CUDA_CHECK(cudaDeviceSynchronize());                                   \
    } while (0)

// Times a callable on the GPU with CUDA events. One warm-up run, then the
// mean over `iters` runs, in milliseconds.
template <typename F>
float time_ms(F&& launch, int iters = 20) {
    launch();
    CUDA_CHECK_LAUNCH();
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms / static_cast<float>(iters);
}

// xorshift32: same numbers on every machine, so results are comparable.
struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed ? seed : 1u) {}
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (next() >> 8) * (1.0f / 16777216.0f);
    }
    int range(int lo, int hi) {  // inclusive
        return lo + static_cast<int>(next() % static_cast<uint32_t>(hi - lo + 1));
    }
};

inline void print_device() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    std::printf("GPU: %s | sm_%d%d | %d SMs | %.1f GB\n", p.name, p.major,
                p.minor, p.multiProcessorCount,
                static_cast<double>(p.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
}

inline void print_row(const char* name, float ms, double rate,
                      const char* unit, bool ok) {
    std::printf("  %-28s %9.3f ms %10.1f %-7s %s\n", name, ms, rate, unit,
                ok ? "PASS" : "FAIL");
}

inline double max_rel_err(const std::vector<float>& got,
                          const std::vector<float>& ref, double floor = 1e-6) {
    double worst = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double denom = std::fmax(std::fabs(static_cast<double>(ref[i])), floor);
        double e = std::fabs(static_cast<double>(got[i]) - ref[i]) / denom;
        if (e > worst) worst = e;
    }
    return worst;
}

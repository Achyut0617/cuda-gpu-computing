// Row-wise softmax over a [rows x cols] matrix (default 4096 x 4096), the
// operation at the heart of attention.
//
//   naive    one thread per row, three passes over the row (max, sum, write).
//            Neighbouring threads read addresses `cols` apart, so loads are
//            not coalesced.
//   fused    one block per row. Threads stride across the row together
//            (coalesced), and the max and sum are found in a single pass with
//            the "online softmax" update, then combined with warp shuffles.
//   warp     one warp per row, 8 rows per block. The (max, sum) pairs are
//            combined with __shfl_xor_sync, which leaves the result in every
//            lane, so no shared memory or __syncthreads() is needed. Best
//            when rows are short (a few thousand columns or fewer), where a
//            whole block per row leaves most threads idle.
//
// Checked against a CPU softmax in double precision.
#include <cfloat>

#include "common.cuh"

__global__ void softmax_naive(const float* x, float* y, int rows, int cols) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* in = x + static_cast<size_t>(r) * cols;
    float* out = y + static_cast<size_t>(r) * cols;
    float m = -FLT_MAX;
    for (int c = 0; c < cols; ++c) m = fmaxf(m, in[c]);
    float s = 0.f;
    for (int c = 0; c < cols; ++c) s += __expf(in[c] - m);
    for (int c = 0; c < cols; ++c) out[c] = __expf(in[c] - m) / s;
}

// Merges two (max, sum-of-exp) pairs: the online-softmax rule.
__device__ __forceinline__ void merge(float& m, float& s, float m2, float s2) {
    float mn = fmaxf(m, m2);
    // Guard the empty case (-FLT_MAX, 0) so it never produces NaN.
    s = (s == 0.f ? 0.f : s * __expf(m - mn)) + (s2 == 0.f ? 0.f : s2 * __expf(m2 - mn));
    m = mn;
}

constexpr int kSoftmaxBlock = 256;

__global__ void softmax_fused(const float* x, float* y, int rows, int cols) {
    const float* in = x + static_cast<size_t>(blockIdx.x) * cols;
    float* out = y + static_cast<size_t>(blockIdx.x) * cols;

    float m = -FLT_MAX, s = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) merge(m, s, in[c], 1.f);

    for (int off = 16; off > 0; off >>= 1) {
        float m2 = __shfl_down_sync(0xffffffffu, m, off);
        float s2 = __shfl_down_sync(0xffffffffu, s, off);
        merge(m, s, m2, s2);
    }
    __shared__ float sm[kSoftmaxBlock / 32], ss[kSoftmaxBlock / 32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { sm[warp] = m; ss[warp] = s; }
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x / 32;
        m = (lane < nw) ? sm[lane] : -FLT_MAX;
        s = (lane < nw) ? ss[lane] : 0.f;
        for (int off = 16; off > 0; off >>= 1) {
            float m2 = __shfl_down_sync(0xffffffffu, m, off);
            float s2 = __shfl_down_sync(0xffffffffu, s, off);
            merge(m, s, m2, s2);
        }
        if (lane == 0) { sm[0] = m; ss[0] = s; }
    }
    __syncthreads();
    const float row_max = sm[0], inv_sum = 1.f / ss[0];
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        out[c] = __expf(in[c] - row_max) * inv_sum;
}

constexpr int kWarpsPerBlock = 8;

__global__ void softmax_warp(const float* x, float* y, int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (r >= rows) return;  // whole warp leaves together
    const float* in = x + static_cast<size_t>(r) * cols;
    float* out = y + static_cast<size_t>(r) * cols;

    float m = -FLT_MAX, s = 0.f;
    for (int c = lane; c < cols; c += 32) merge(m, s, in[c], 1.f);
    // Butterfly: after 5 steps every lane holds the row's max and sum.
    for (int mask = 16; mask > 0; mask >>= 1) {
        float m2 = __shfl_xor_sync(0xffffffffu, m, mask);
        float s2 = __shfl_xor_sync(0xffffffffu, s, mask);
        merge(m, s, m2, s2);
    }
    const float inv_sum = 1.f / s;
    for (int c = lane; c < cols; c += 32) out[c] = __expf(in[c] - m) * inv_sum;
}

int main(int argc, char** argv) {
    const int rows = (argc > 1) ? std::atoi(argv[1]) : 4096;
    const int cols = (argc > 2) ? std::atoi(argv[2]) : 4096;
    print_device();
    std::printf("softmax: %d rows x %d cols\n", rows, cols);
    const size_t total = static_cast<size_t>(rows) * cols;

    std::vector<float> x(total), ref(total), got(total);
    Rng rng(3);
    for (auto& v : x) v = rng.uniform(-8.f, 8.f);
    for (int r = 0; r < rows; ++r) {
        const float* in = &x[static_cast<size_t>(r) * cols];
        double m = -1e300, s = 0.0;
        for (int c = 0; c < cols; ++c) m = std::fmax(m, in[c]);
        for (int c = 0; c < cols; ++c) s += std::exp(in[c] - m);
        for (int c = 0; c < cols; ++c)
            ref[static_cast<size_t>(r) * cols + c] = static_cast<float>(std::exp(in[c] - m) / s);
    }

    float *dx, *dy;
    CUDA_CHECK(cudaMalloc(&dx, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dy, total * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dx, x.data(), total * sizeof(float), cudaMemcpyHostToDevice));

    // Bytes moved by an ideal kernel: read x once, write y once.
    const double bytes = 2.0 * total * sizeof(float);
    bool all_ok = true;
    auto check = [&](const char* name, float ms) {
        CUDA_CHECK(cudaMemcpy(got.data(), dy, total * sizeof(float), cudaMemcpyDeviceToHost));
        // Absolute error relative to the largest possible probability (1).
        double worst = 0.0;
        for (size_t i = 0; i < total; ++i)
            worst = std::fmax(worst, std::fabs(static_cast<double>(got[i]) - ref[i]));
        bool ok = worst < 1e-5;
        all_ok &= ok;
        print_row(name, ms, bytes / ms / 1e6, "GB/s", ok);
    };

    CUDA_CHECK(cudaMemset(dy, 0, total * sizeof(float)));
    float ms = time_ms([&] { softmax_naive<<<(rows + 127) / 128, 128>>>(dx, dy, rows, cols); }, 5);
    check("naive (thread per row)", ms);

    CUDA_CHECK(cudaMemset(dy, 0, total * sizeof(float)));
    ms = time_ms([&] { softmax_fused<<<rows, kSoftmaxBlock>>>(dx, dy, rows, cols); });
    check("fused online (block per row)", ms);

    CUDA_CHECK(cudaMemset(dy, 0, total * sizeof(float)));
    const int warp_blocks = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
    ms = time_ms([&] { softmax_warp<<<warp_blocks, kWarpsPerBlock * 32>>>(dx, dy, rows, cols); });
    check("online (warp per row)", ms);

    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dy));
    return all_ok ? 0 : 1;
}

// C = A x B for square matrices (default 1024), three kernels:
//
//   fp32 naive   one thread per C element, every operand read from global
//                memory: each A and B value is loaded N times.
//   fp32 tiled   the block stages 32x32 tiles of A and B in shared memory, so
//                each global value is loaded N/32 times instead of N.
//   int8 dp4a    the quantized-inference case: int8 inputs, int32 output.
//                __dp4a multiplies four int8 pairs and adds them in one
//                instruction. B is stored transposed so both operands are
//                read as packed 4-byte words.
//
// fp32 results are checked against a CPU reference (relative error), int8
// results must match the CPU exactly.
#include "common.cuh"

constexpr int kTile = 32;

__global__ void matmul_naive(const float* A, const float* B, float* C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= n) return;
    float acc = 0.f;
    for (int k = 0; k < n; ++k) acc += A[row * n + k] * B[k * n + col];
    C[row * n + col] = acc;
}

__global__ void matmul_tiled(const float* A, const float* B, float* C, int n) {
    __shared__ float As[kTile][kTile];
    __shared__ float Bs[kTile][kTile + 1];  // +1 column avoids bank conflicts
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * kTile + ty;
    int col = blockIdx.x * kTile + tx;
    float acc = 0.f;
    for (int t = 0; t < n; t += kTile) {
        As[ty][tx] = (row < n && t + tx < n) ? A[row * n + t + tx] : 0.f;
        Bs[ty][tx] = (t + ty < n && col < n) ? B[(t + ty) * n + col] : 0.f;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kTile; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < n && col < n) C[row * n + col] = acc;
}

// A: n x n int8, row-major. Bt: B transposed, n x n int8, row-major.
// Both are viewed as int32 words of four int8 values; n must be a multiple
// of 4. A block computes a 16x16 tile of C, stepping through K 64 bytes
// (16 words) at a time.
constexpr int kTileI8 = 16;

__global__ void matmul_int8_dp4a(const int* A, const int* Bt, int* C, int n) {
    __shared__ int As[kTileI8][kTileI8 + 1];
    __shared__ int Bs[kTileI8][kTileI8 + 1];
    const int words = n / 4;
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * kTileI8 + ty;
    int bt_row = blockIdx.x * kTileI8 + ty;  // the C column this row of Bt feeds
    int acc = 0;
    for (int w = 0; w < words; w += kTileI8) {
        As[ty][tx] = (row < n && w + tx < words) ? A[row * words + w + tx] : 0;
        Bs[ty][tx] = (bt_row < n && w + tx < words) ? Bt[bt_row * words + w + tx] : 0;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kTileI8; ++k) acc = __dp4a(As[ty][k], Bs[tx][k], acc);
        __syncthreads();
    }
    int col = blockIdx.x * kTileI8 + tx;
    if (row < n && col < n) C[row * n + col] = acc;
}

int main(int argc, char** argv) {
    const int n = (argc > 1) ? std::atoi(argv[1]) : 1024;
    if (n % 4 != 0) { std::fprintf(stderr, "n must be a multiple of 4\n"); return 2; }
    print_device();
    std::printf("matmul: %d x %d x %d\n", n, n, n);
    const size_t nn = static_cast<size_t>(n) * n;
    const double ops = 2.0 * n * n * n;

    // ---------- fp32 ----------
    std::vector<float> A(nn), B(nn), ref(nn, 0.f), got(nn);
    Rng rng(7);
    for (auto& x : A) x = rng.uniform(-1.f, 1.f);
    for (auto& x : B) x = rng.uniform(-1.f, 1.f);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            float a = A[i * n + k];
            for (int j = 0; j < n; ++j) ref[i * n + j] += a * B[k * n + j];
        }

    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, nn * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, nn * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, nn * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, A.data(), nn * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, B.data(), nn * sizeof(float), cudaMemcpyHostToDevice));

    bool all_ok = true;
    dim3 block(kTile, kTile), grid((n + kTile - 1) / kTile, (n + kTile - 1) / kTile);
    auto check_fp32 = [&](const char* name, float ms) {
        CUDA_CHECK(cudaMemcpy(got.data(), dC, nn * sizeof(float), cudaMemcpyDeviceToHost));
        // Values are sums of n products in [-1,1]; compare against the
        // typical magnitude, not each (possibly near-zero) element.
        double err = max_rel_err(got, ref, std::sqrt(static_cast<double>(n)));
        bool ok = err < 1e-4;
        all_ok &= ok;
        print_row(name, ms, ops / ms / 1e6, "GFLOP/s", ok);
    };

    CUDA_CHECK(cudaMemset(dC, 0, nn * sizeof(float)));
    float ms = time_ms([&] { matmul_naive<<<grid, block>>>(dA, dB, dC, n); }, 5);
    check_fp32("fp32 naive", ms);

    CUDA_CHECK(cudaMemset(dC, 0, nn * sizeof(float)));
    ms = time_ms([&] { matmul_tiled<<<grid, block>>>(dA, dB, dC, n); }, 10);
    check_fp32("fp32 shared-memory tiled", ms);

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));

    // ---------- int8 ----------
    std::vector<int8_t> A8(nn), Bt8(nn);
    for (auto& x : A8) x = static_cast<int8_t>(rng.range(-127, 127));
    for (auto& x : Bt8) x = static_cast<int8_t>(rng.range(-127, 127));
    std::vector<int> ref8(nn), got8(nn);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            int acc = 0;
            for (int k = 0; k < n; ++k) acc += int(A8[i * n + k]) * int(Bt8[j * n + k]);
            ref8[i * n + j] = acc;
        }

    int *dA8, *dB8, *dC8;
    CUDA_CHECK(cudaMalloc(&dA8, nn));
    CUDA_CHECK(cudaMalloc(&dB8, nn));
    CUDA_CHECK(cudaMalloc(&dC8, nn * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(dA8, A8.data(), nn, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB8, Bt8.data(), nn, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dC8, 0, nn * sizeof(int)));

    dim3 b8(kTileI8, kTileI8), g8((n + kTileI8 - 1) / kTileI8, (n + kTileI8 - 1) / kTileI8);
    ms = time_ms([&] { matmul_int8_dp4a<<<g8, b8>>>(dA8, dB8, dC8, n); }, 10);
    CUDA_CHECK(cudaMemcpy(got8.data(), dC8, nn * sizeof(int), cudaMemcpyDeviceToHost));
    bool ok8 = (got8 == ref8);
    all_ok &= ok8;
    print_row("int8 dp4a tiled", ms, ops / ms / 1e6, "GOP/s", ok8);

    CUDA_CHECK(cudaFree(dA8));
    CUDA_CHECK(cudaFree(dB8));
    CUDA_CHECK(cudaFree(dC8));
    return all_ok ? 0 : 1;
}

// C = A x B for square matrices (default 1024), five kernels:
//
//   fp32 naive   one thread per C element, every operand read from global
//                memory: each A and B value is loaded N times.
//   fp32 tiled   the block stages 32x32 tiles of A and B in shared memory, so
//                each global value is loaded N/32 times instead of N.
//   fp32 4x4     register blocking: a block computes a 64x64 tile of C and
//                each thread a 4x4 piece of it, held in registers. Every
//                value read from shared memory is used 4 times, so shared
//                memory traffic drops 4x against the tiled kernel.
//   int8 dp4a    the quantized-inference case: int8 inputs, int32 output.
//                __dp4a multiplies four int8 pairs and adds them in one
//                instruction. B is stored transposed so both operands are
//                read as packed 4-byte words.
//
// fp32 results are checked against a CPU reference (relative error), int8
// results must match the CPU exactly.
//
//   fp16 wmma    tensor cores through the WMMA API (sm_70+): fp16 inputs,
//                fp32 accumulation. Each warp owns one 16x16 tile of C and
//                issues one mma_sync per 16-wide step of K. Checked against a
//                CPU product of the same fp16-rounded inputs.
#include <cuda_fp16.h>
#include <mma.h>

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

// Register-blocked fp32: 64x64 C tile per block, 16x16 threads, each thread
// a 4x4 sub-tile. K is walked 16 at a time. The A tile is stored transposed
// (As[k][row]) so a thread's four A values for one k sit next to each other.
constexpr int kBM = 64, kBN = 64, kBK = 16, kTM = 4, kTN = 4;
constexpr int kRegThreads = (kBM / kTM) * (kBN / kTN);  // 256

__global__ void matmul_regblock(const float* A, const float* B, float* C, int n) {
    __shared__ float As[kBK][kBM + 4];  // +4 spreads the transposed stores over banks
    __shared__ float Bs[kBK][kBN];
    const int tx = threadIdx.x, ty = threadIdx.y;  // 16 x 16
    const int tid = ty * blockDim.x + tx;
    const int row0 = blockIdx.y * kBM, col0 = blockIdx.x * kBN;

    float acc[kTM][kTN] = {};
    for (int t = 0; t < n; t += kBK) {
        // 64x16 A values and 16x64 B values, 4 of each per thread. Consecutive
        // threads read consecutive addresses in global memory.
        for (int l = tid; l < kBM * kBK; l += kRegThreads) {
            int r = l / kBK, k = l % kBK;
            int gr = row0 + r, gk = t + k;
            As[k][r] = (gr < n && gk < n) ? A[static_cast<size_t>(gr) * n + gk] : 0.f;
        }
        for (int l = tid; l < kBK * kBN; l += kRegThreads) {
            int k = l / kBN, c = l % kBN;
            int gk = t + k, gc = col0 + c;
            Bs[k][c] = (gk < n && gc < n) ? B[static_cast<size_t>(gk) * n + gc] : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kBK; ++k) {
            float a[kTM], b[kTN];
#pragma unroll
            for (int i = 0; i < kTM; ++i) a[i] = As[k][ty * kTM + i];
#pragma unroll
            for (int j = 0; j < kTN; ++j) b[j] = Bs[k][tx * kTN + j];
#pragma unroll
            for (int i = 0; i < kTM; ++i)
#pragma unroll
                for (int j = 0; j < kTN; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < kTM; ++i) {
        int r = row0 + ty * kTM + i;
#pragma unroll
        for (int j = 0; j < kTN; ++j) {
            int c = col0 + tx * kTN + j;
            if (r < n && c < n) C[static_cast<size_t>(r) * n + c] = acc[i][j];
        }
    }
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

// Tensor-core matmul: one warp per 16x16 C tile. Blocks are 4 warps wide and
// 4 tall (128 x 4 threads), so a block covers a 64x64 tile of C. All threads
// of a warp share threadIdx.y, so every check below is warp-uniform, as WMMA
// requires. n must be a multiple of 16.
constexpr int kWmma = 16;

__global__ void matmul_wmma(const half* A, const half* B, float* C, int n) {
    using namespace nvcuda;
    const int tile_row = blockIdx.y * blockDim.y + threadIdx.y;
    const int tile_col = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    if (tile_row * kWmma >= n || tile_col * kWmma >= n) return;

    wmma::fragment<wmma::matrix_a, kWmma, kWmma, kWmma, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, kWmma, kWmma, kWmma, half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, kWmma, kWmma, kWmma, float> acc;
    wmma::fill_fragment(acc, 0.f);

    const half* a_row = A + static_cast<size_t>(tile_row) * kWmma * n;
    const half* b_col = B + static_cast<size_t>(tile_col) * kWmma;
    for (int k = 0; k < n; k += kWmma) {
        wmma::load_matrix_sync(a, a_row + k, n);
        wmma::load_matrix_sync(b, b_col + static_cast<size_t>(k) * n, n);
        wmma::mma_sync(acc, a, b, acc);
    }
    float* c_tile = C + static_cast<size_t>(tile_row) * kWmma * n + tile_col * kWmma;
    wmma::store_matrix_sync(c_tile, acc, n, wmma::mem_row_major);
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

    CUDA_CHECK(cudaMemset(dC, 0, nn * sizeof(float)));
    dim3 rb_block(kBN / kTN, kBM / kTM), rb_grid((n + kBN - 1) / kBN, (n + kBM - 1) / kBM);
    ms = time_ms([&] { matmul_regblock<<<rb_grid, rb_block>>>(dA, dB, dC, n); }, 10);
    check_fp32("fp32 register-blocked 4x4", ms);

    // ---------- fp16 tensor cores ----------
    if (n % kWmma == 0) {
        std::vector<half> A16(nn), B16(nn);
        std::vector<float> Ar(nn), Br(nn), ref16(nn, 0.f);
        for (size_t i = 0; i < nn; ++i) {
            A16[i] = __float2half(A[i]); Ar[i] = __half2float(A16[i]);
            B16[i] = __float2half(B[i]); Br[i] = __half2float(B16[i]);
        }
        // Products of fp16 values are exact in fp32, so the reference only
        // differs from the GPU in the order of the fp32 additions.
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < n; ++k) {
                float a = Ar[i * n + k];
                for (int j = 0; j < n; ++j) ref16[i * n + j] += a * Br[k * n + j];
            }
        half *dA16, *dB16;
        CUDA_CHECK(cudaMalloc(&dA16, nn * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dB16, nn * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(dA16, A16.data(), nn * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB16, B16.data(), nn * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(dC, 0, nn * sizeof(float)));

        const int tiles = n / kWmma;
        dim3 wb(4 * 32, 4), wg((tiles + 3) / 4, (tiles + 3) / 4);
        ms = time_ms([&] { matmul_wmma<<<wg, wb>>>(dA16, dB16, dC, n); }, 10);
        CUDA_CHECK(cudaMemcpy(got.data(), dC, nn * sizeof(float), cudaMemcpyDeviceToHost));
        double err = max_rel_err(got, ref16, std::sqrt(static_cast<double>(n)));
        bool ok = err < 1e-3;
        all_ok &= ok;
        print_row("fp16 tensor cores (wmma)", ms, ops / ms / 1e6, "GFLOP/s", ok);
        CUDA_CHECK(cudaFree(dA16));
        CUDA_CHECK(cudaFree(dB16));
    } else {
        std::printf("  %-28s skipped: n must be a multiple of 16\n", "fp16 tensor cores (wmma)");
    }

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

// Inclusive prefix sum (scan) of 16M ints: out[i] = in[0] + ... + in[i].
//
// A scan of any length is built from a block-level scan in three steps:
//   1. every block scans its own chunk and writes the chunk's total
//   2. the totals are scanned (recursively, by the same code)
//   3. every element adds the scanned total of all chunks before its own
//
// Block-level versions:
//   hillis-steele  log2(B) steps, each adding the value `offset` places back.
//                  Simple, but O(B log B) additions; double-buffered so no
//                  thread reads a value another thread is overwriting.
//   blelloch       work-efficient: an up-sweep builds a sum tree in place, a
//                  down-sweep turns it into an exclusive scan. O(B) additions,
//                  2 log2(B) steps; each of 256 threads handles 2 of the 512
//                  elements in the chunk.
//
// Integers are used so the result must match the CPU exactly.
#include <numeric>

#include "common.cuh"

constexpr int kHsBlock = 256;

__global__ void scan_block_hillis_steele(const int* in, int* out, int* block_sums, int n) {
    __shared__ int buf[2][kHsBlock];
    const int t = threadIdx.x;
    const int i = blockIdx.x * kHsBlock + t;
    int cur = 0;
    buf[cur][t] = (i < n) ? in[i] : 0;
    __syncthreads();
    for (int offset = 1; offset < kHsBlock; offset *= 2) {
        const int nxt = 1 - cur;
        buf[nxt][t] = buf[cur][t] + (t >= offset ? buf[cur][t - offset] : 0);
        cur = nxt;
        __syncthreads();
    }
    if (i < n) out[i] = buf[cur][t];
    if (t == kHsBlock - 1) block_sums[blockIdx.x] = buf[cur][t];
}

constexpr int kBlThreads = 256, kBlChunk = 2 * kBlThreads;

__global__ void scan_block_blelloch(const int* in, int* out, int* block_sums, int n) {
    __shared__ int s[kBlChunk];
    __shared__ int total;
    const int t = threadIdx.x;
    const int base = blockIdx.x * kBlChunk;
    const int x0 = (base + t < n) ? in[base + t] : 0;
    const int x1 = (base + t + kBlThreads < n) ? in[base + t + kBlThreads] : 0;
    s[t] = x0;
    s[t + kBlThreads] = x1;

    // Up-sweep: after this, s[kBlChunk - 1] holds the chunk total.
    int offset = 1;
    for (int d = kBlChunk / 2; d > 0; d >>= 1) {
        __syncthreads();
        if (t < d) {
            const int ai = offset * (2 * t + 1) - 1, bi = offset * (2 * t + 2) - 1;
            s[bi] += s[ai];
        }
        offset *= 2;
    }
    if (t == 0) { total = s[kBlChunk - 1]; s[kBlChunk - 1] = 0; }

    // Down-sweep: pass prefixes back down the tree (exclusive scan).
    for (int d = 1; d < kBlChunk; d *= 2) {
        offset >>= 1;
        __syncthreads();
        if (t < d) {
            const int ai = offset * (2 * t + 1) - 1, bi = offset * (2 * t + 2) - 1;
            const int tmp = s[ai];
            s[ai] = s[bi];
            s[bi] += tmp;
        }
    }
    __syncthreads();

    // Exclusive + own value = inclusive.
    if (base + t < n) out[base + t] = s[t] + x0;
    if (base + t + kBlThreads < n) out[base + t + kBlThreads] = s[t + kBlThreads] + x1;
    if (t == 0) block_sums[blockIdx.x] = total;
}

// Step 3: element i adds the scanned totals of the chunks before its own.
__global__ void add_chunk_offsets(int* out, const int* scanned_sums, int n, int chunk) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && i >= chunk) out[i] += scanned_sums[i / chunk - 1];
}

// A block-level scan kernel and the shape it expects.
struct Variant {
    const char* name;
    void (*kernel)(const int*, int*, int*, int);
    int threads;  // threads per block
    int chunk;    // elements scanned per block
};

// Scratch buffers for every level of the recursion, allocated once so the
// timed runs do no cudaMalloc.
class ScanPlan {
  public:
    ScanPlan(const Variant& v, int n) : v_(v) {
        // One level per kernel launch, down to a single block (always at
        // least one level: even one block writes its total).
        for (int len = n;;) {
            const int blocks = (len + v.chunk - 1) / v.chunk;
            int *sums, *scanned;
            CUDA_CHECK(cudaMalloc(&sums, blocks * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&scanned, blocks * sizeof(int)));
            sums_.push_back(sums);
            scanned_.push_back(scanned);
            if (blocks == 1) break;
            len = blocks;
        }
    }
    ~ScanPlan() {
        for (int* p : sums_) cudaFree(p);
        for (int* p : scanned_) cudaFree(p);
    }
    ScanPlan(const ScanPlan&) = delete;
    ScanPlan& operator=(const ScanPlan&) = delete;

    void run(const int* in, int* out, int n) const { run_level(in, out, n, 0); }

  private:
    void run_level(const int* in, int* out, int n, size_t level) const {
        const int blocks = (n + v_.chunk - 1) / v_.chunk;
        v_.kernel<<<blocks, v_.threads>>>(in, out, sums_[level], n);
        if (blocks > 1) {
            run_level(sums_[level], scanned_[level], blocks, level + 1);
            add_chunk_offsets<<<(n + 255) / 256, 256>>>(out, scanned_[level], n, v_.chunk);
        }
    }

    Variant v_;
    std::vector<int*> sums_, scanned_;
};

int main(int argc, char** argv) {
    const int n = (argc > 1) ? std::atoi(argv[1]) : (1 << 24);
    if (n <= 0) { std::fprintf(stderr, "n must be positive\n"); return 2; }
    print_device();
    std::printf("scan: inclusive prefix sum of %d ints (%.0f MB)\n", n, n * 4.0 / 1e6);

    // Values 0..9 keep the total of 16M elements well inside int range.
    std::vector<int> h(n), ref(n), got(n);
    Rng rng(11);
    for (auto& x : h) x = rng.range(0, 9);
    std::partial_sum(h.begin(), h.end(), ref.begin());

    int *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_in, h.data(), n * sizeof(int), cudaMemcpyHostToDevice));

    const Variant variants[] = {
        {"hillis-steele (256/block)", scan_block_hillis_steele, kHsBlock, kHsBlock},
        {"blelloch (512/block)", scan_block_blelloch, kBlThreads, kBlChunk},
    };

    // Ideal traffic: read the input once and write the output once.
    const double bytes = 2.0 * n * sizeof(int);
    bool all_ok = true;
    for (const auto& v : variants) {
        ScanPlan plan(v, n);
        CUDA_CHECK(cudaMemset(d_out, 0, n * sizeof(int)));
        float ms = time_ms([&] { plan.run(d_in, d_out, n); });
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, n * sizeof(int), cudaMemcpyDeviceToHost));
        bool ok = (got == ref);
        all_ok &= ok;
        print_row(v.name, ms, bytes / ms / 1e6, "GB/s", ok);
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    return all_ok ? 0 : 1;
}

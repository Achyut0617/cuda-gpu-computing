// 2D convolution of a 4096 x 4096 grayscale float image with a (2R+1)^2
// Gaussian filter (default R = 3, a 7x7 blur). Borders clamp to the nearest
// edge pixel.
//
//   naive      one thread per output pixel; the filter is read from global
//              memory like the image.
//   constant   the filter lives in __constant__ memory. All threads of a warp
//              read the same filter weight at the same time, which the
//              constant cache serves as one broadcast.
//   tiled      a 16x16 block first copies its (16+2R)^2 input tile, halo
//              included, into shared memory, so each input pixel is read
//              from global memory about once instead of (2R+1)^2 times.
//   separable  a Gaussian is the outer product of two 1D filters, so the blur
//              is a row pass then a column pass: 2(2R+1) multiply-adds per
//              pixel instead of (2R+1)^2 (14 vs 49 for R = 3), at the cost of
//              writing and re-reading one intermediate image. Edge clamping
//              is also per-axis, so the result equals the 2D blur.
//
// Checked against a CPU convolution; the separable version adds in a
// different order, so it is allowed a slightly larger difference.
#include "common.cuh"

constexpr int kMaxRadius = 8;
constexpr int kMaxTaps = (2 * kMaxRadius + 1) * (2 * kMaxRadius + 1);
__constant__ float c_filter[kMaxTaps];

__host__ __device__ __forceinline__ int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__global__ void conv_naive(const float* img, float* out, const float* filter,
                           int w, int h, int r) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const int k = 2 * r + 1;
    float acc = 0.f;
    for (int dy = -r; dy <= r; ++dy)
        for (int dx = -r; dx <= r; ++dx)
            acc += filter[(dy + r) * k + dx + r] *
                   img[clampi(y + dy, 0, h - 1) * w + clampi(x + dx, 0, w - 1)];
    out[y * w + x] = acc;
}

__global__ void conv_constant(const float* img, float* out, int w, int h, int r) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const int k = 2 * r + 1;
    float acc = 0.f;
    for (int dy = -r; dy <= r; ++dy)
        for (int dx = -r; dx <= r; ++dx)
            acc += c_filter[(dy + r) * k + dx + r] *
                   img[clampi(y + dy, 0, h - 1) * w + clampi(x + dx, 0, w - 1)];
    out[y * w + x] = acc;
}

constexpr int kTile = 16;
constexpr int kMaxSide = kTile + 2 * kMaxRadius;

__global__ void conv_tiled(const float* img, float* out, int w, int h, int r) {
    __shared__ float tile[kMaxSide][kMaxSide + 1];  // +1 against bank conflicts
    const int side = kTile + 2 * r;
    const int x0 = blockIdx.x * kTile - r, y0 = blockIdx.y * kTile - r;
    const int tid = threadIdx.y * kTile + threadIdx.x;

    // 256 threads load side*side pixels (484 for R = 3), clamping at edges.
    for (int l = tid; l < side * side; l += kTile * kTile) {
        const int ty = l / side, tx = l % side;
        tile[ty][tx] = img[clampi(y0 + ty, 0, h - 1) * w + clampi(x0 + tx, 0, w - 1)];
    }
    __syncthreads();

    const int x = blockIdx.x * kTile + threadIdx.x;
    const int y = blockIdx.y * kTile + threadIdx.y;
    if (x >= w || y >= h) return;
    const int k = 2 * r + 1;
    float acc = 0.f;
    for (int dy = 0; dy < k; ++dy)
        for (int dx = 0; dx < k; ++dx)
            acc += c_filter[dy * k + dx] * tile[threadIdx.y + dy][threadIdx.x + dx];
    out[y * w + x] = acc;
}

__constant__ float c_taps[2 * kMaxRadius + 1];

__global__ void conv_rows(const float* img, float* out, int w, int h, int r) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const float* row = img + static_cast<size_t>(y) * w;
    float acc = 0.f;
    for (int d = -r; d <= r; ++d) acc += c_taps[d + r] * row[clampi(x + d, 0, w - 1)];
    out[static_cast<size_t>(y) * w + x] = acc;
}

__global__ void conv_cols(const float* img, float* out, int w, int h, int r) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float acc = 0.f;
    for (int d = -r; d <= r; ++d)
        acc += c_taps[d + r] * img[static_cast<size_t>(clampi(y + d, 0, h - 1)) * w + x];
    out[static_cast<size_t>(y) * w + x] = acc;
}

// Normalised Gaussian weights, 1D (length 2r+1) and their 2D outer product.
static std::vector<float> gaussian_1d(int r) {
    std::vector<float> g(2 * r + 1);
    const double sigma = r > 0 ? r / 2.0 : 1.0;
    double sum = 0.0;
    for (int i = -r; i <= r; ++i) sum += (g[i + r] = static_cast<float>(std::exp(-i * i / (2 * sigma * sigma))));
    for (auto& v : g) v = static_cast<float>(v / sum);
    return g;
}

static std::vector<float> outer(const std::vector<float>& g) {
    std::vector<float> f(g.size() * g.size());
    for (size_t i = 0; i < g.size(); ++i)
        for (size_t j = 0; j < g.size(); ++j) f[i * g.size() + j] = g[i] * g[j];
    return f;
}

static void conv_cpu(const std::vector<float>& img, std::vector<float>& out,
                     const std::vector<float>& filter, int w, int h, int r) {
    const int k = 2 * r + 1;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float acc = 0.f;
            for (int dy = -r; dy <= r; ++dy)
                for (int dx = -r; dx <= r; ++dx)
                    acc += filter[(dy + r) * k + dx + r] *
                           img[clampi(y + dy, 0, h - 1) * w + clampi(x + dx, 0, w - 1)];
            out[y * w + x] = acc;
        }
}

int main(int argc, char** argv) {
    const int w = (argc > 1) ? std::atoi(argv[1]) : 4096;
    const int h = (argc > 2) ? std::atoi(argv[2]) : 4096;
    const int r = (argc > 3) ? std::atoi(argv[3]) : 3;
    if (w <= 0 || h <= 0 || r < 0 || r > kMaxRadius) {
        std::fprintf(stderr, "usage: convolution [width] [height] [radius 0..%d]\n", kMaxRadius);
        return 2;
    }
    print_device();
    std::printf("convolution: %d x %d image, %dx%d Gaussian\n", w, h, 2 * r + 1, 2 * r + 1);
    const size_t px = static_cast<size_t>(w) * h;

    std::vector<float> img(px), ref(px), got(px);
    Rng rng(21);
    for (auto& v : img) v = rng.uniform(0.f, 1.f);
    const std::vector<float> g = gaussian_1d(r);
    const std::vector<float> filter = outer(g);
    conv_cpu(img, ref, filter, w, h, r);

    float *d_img, *d_out, *d_filter;
    CUDA_CHECK(cudaMalloc(&d_img, px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_filter, filter.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_img, img.data(), px * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_filter, filter.data(), filter.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpyToSymbol(c_filter, filter.data(), filter.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_taps, g.data(), g.size() * sizeof(float)));
    float* d_tmp;  // row-filtered image for the separable version
    CUDA_CHECK(cudaMalloc(&d_tmp, px * sizeof(float)));

    // Ideal traffic: every pixel read once and written once.
    const double bytes = 2.0 * px * sizeof(float);
    bool all_ok = true;
    auto check = [&](const char* name, float ms, double tol) {
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, px * sizeof(float), cudaMemcpyDeviceToHost));
        double worst = 0.0;
        for (size_t i = 0; i < px; ++i)
            worst = std::fmax(worst, std::fabs(static_cast<double>(got[i]) - ref[i]));
        bool ok = worst < tol;
        all_ok &= ok;
        print_row(name, ms, bytes / ms / 1e6, "GB/s", ok);
    };

    dim3 block(kTile, kTile), grid((w + kTile - 1) / kTile, (h + kTile - 1) / kTile);
    CUDA_CHECK(cudaMemset(d_out, 0, px * sizeof(float)));
    float ms = time_ms([&] { conv_naive<<<grid, block>>>(d_img, d_out, d_filter, w, h, r); });
    check("naive (filter in global)", ms, 1e-5);

    CUDA_CHECK(cudaMemset(d_out, 0, px * sizeof(float)));
    ms = time_ms([&] { conv_constant<<<grid, block>>>(d_img, d_out, w, h, r); });
    check("filter in constant memory", ms, 1e-5);

    CUDA_CHECK(cudaMemset(d_out, 0, px * sizeof(float)));
    ms = time_ms([&] { conv_tiled<<<grid, block>>>(d_img, d_out, w, h, r); });
    check("shared-memory tile + halo", ms, 1e-5);

    CUDA_CHECK(cudaMemset(d_out, 0, px * sizeof(float)));
    ms = time_ms([&] {
        conv_rows<<<grid, block>>>(d_img, d_tmp, w, h, r);
        conv_cols<<<grid, block>>>(d_tmp, d_out, w, h, r);
    });
    check("separable (rows, then cols)", ms, 1e-5);

    CUDA_CHECK(cudaFree(d_img));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_filter));
    CUDA_CHECK(cudaFree(d_tmp));
    return all_ok ? 0 : 1;
}

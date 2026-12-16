# CUDA Scan & Histogram

Two building blocks of GPU data processing, each written several ways and
benchmarked against NVIDIA's CUB library on the same GPU.

| Benchmark | Versions | What the steps teach |
|---|---|---|
| [`scan`](src/scan.cu) — inclusive prefix sum of 16M ints | Hillis-Steele → Blelloch (work-efficient) → warp shuffle → `cub::DeviceScan` | scanning arrays of any length from a block scan (scan chunks, scan the chunk totals recursively, add them back), O(n log n) vs O(n) work, `__shfl_up_sync`, single-pass decoupled look-back in CUB |
| [`histogram`](src/histogram.cu) — 256 bins over 64M bytes | global atomics → shared-memory privatised → `cub::DeviceHistogram` | atomic contention, privatisation, 4-bytes-per-load reads; each version runs on uniform and on skewed input (90% of bytes in 4 bins) |

Scan uses integers and histogram counts are integers, so every GPU result is
compared with the CPU exactly before its time is printed (`PASS` / `FAIL`).

## Build and run

Needs an NVIDIA GPU, the CUDA Toolkit (11.0+, which includes CUB) and a C++17
compiler. `ARCH` is your GPU generation: `sm_86` for RTX 30-series laptops
such as the RTX 2050, `sm_75` for RTX 20 / GTX 16, `sm_89` for RTX 40.

```bash
make            # builds bin/scan and bin/histogram
make run        # runs both and saves output to results/
```

Sizes can be passed: `bin/scan 1000000`, `bin/histogram 4000000` (a multiple
of 4).

## Results

Measured on: _pending — run `make run`_

| Benchmark | Version | Time (ms) | Throughput |
|---|---|---|---|
| scan | Hillis-Steele | | GB/s |
| scan | Blelloch | | GB/s |
| scan | warp shuffle | | GB/s |
| scan | cub::DeviceScan | | GB/s |
| histogram (uniform) | global atomics | | GB/s |
| histogram (uniform) | shared-memory private | | GB/s |
| histogram (uniform) | cub::DeviceHistogram | | GB/s |
| histogram (skewed) | global atomics | | GB/s |
| histogram (skewed) | shared-memory private | | GB/s |
| histogram (skewed) | cub::DeviceHistogram | | GB/s |

Both are memory-bound: compare the GB/s with your GPU's peak bandwidth. The
three-step scan moves the data about twice, so expect CUB's single-pass scan
to be close to 2× faster than the best hand-written version.

## Next

- Single-pass scan with decoupled look-back, written by hand
- Warp-aggregated atomics for the histogram (one atomic per distinct value in
  a warp, using `__match_any_sync`)
- Stream compaction (keep the elements that pass a test) built on the scan

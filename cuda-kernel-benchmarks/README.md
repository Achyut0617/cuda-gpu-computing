# CUDA Kernel Benchmarks

Three GPU kernels that every ML system depends on, each written several ways
so the speed-up of every optimisation can be measured on the same GPU:

| Benchmark | Versions | What the steps teach |
|---|---|---|
| [`reduction`](src/reduction.cu) — sum of 32M floats | interleaved → sequential addressing → grid-stride + warp shuffle | warp divergence, shared-memory bank conflicts, `__shfl_down_sync`, memory bandwidth as the limit |
| [`matmul`](src/matmul.cu) — 1024³ matrix multiply | fp32 naive → fp32 shared-memory tiled → **int8 `__dp4a`** | data reuse through tiling, padding against bank conflicts, quantized INT8 inference with 4-way packed dot products |
| [`softmax`](src/softmax.cu) — 4096 × 4096, row-wise | thread per row (3 passes) → block per row with **online softmax** | coalesced loads, single-pass max + sum (the trick behind FlashAttention), numerically safe merging |

Every kernel is checked against a CPU reference before its time is printed
(`PASS` / `FAIL`). Integer matmul must match the CPU exactly.

## Build and run

Needs an NVIDIA GPU, the CUDA Toolkit (11.0+) and a C++17 compiler.
`ARCH` is your GPU generation: `sm_86` for RTX 30-series laptops such as the
RTX 2050, `sm_75` for RTX 20 / GTX 16, `sm_89` for RTX 40.

Linux / WSL:

```bash
make            # builds bin/reduction, bin/matmul, bin/softmax
make run        # runs all three and saves output to results/
```

Windows (from the *x64 Native Tools Command Prompt for VS*):

```bat
build.bat sm_86
```

Each program also takes sizes: `bin/matmul 2048`, `bin/softmax 8192 1024`,
`bin/reduction 67108864`.

## Results

Measured on: _pending — run `make run` and commit `results/`_

| Kernel | Version | Time (ms) | Throughput |
|---|---|---|---|
| reduction | v1 interleaved | | GB/s |
| reduction | v2 sequential | | GB/s |
| reduction | v3 shuffle | | GB/s |
| matmul | fp32 naive | | GFLOP/s |
| matmul | fp32 tiled | | GFLOP/s |
| matmul | int8 dp4a | | GOP/s |
| softmax | naive | | GB/s |
| softmax | fused online | | GB/s |

Reductions and softmax are limited by memory bandwidth, so compare their GB/s
with your GPU's peak. Matmul is limited by compute.

## Continuous integration

[`cuda-compile.yml`](../.github/workflows/cuda-compile.yml) compiles every
kernel for `sm_75`, `sm_86` and `sm_89` on each push, with warnings treated as
errors. GitHub's runners have no GPU, so benchmarks are run on real hardware.

## Next

- Compare matmul against cuBLAS and profile each version with Nsight Compute
- Register-blocked matmul (each thread computes a 4×4 or 8×8 block of C)
- Tensor-core matmul with WMMA
- Wrap the fused softmax and int8 matmul as a PyTorch extension

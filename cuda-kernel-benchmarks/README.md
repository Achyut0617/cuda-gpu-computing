# CUDA Kernel Benchmarks

Three GPU kernels that every ML system depends on, each written several ways
so the speed-up of every optimisation can be measured on the same GPU:

| Benchmark | Versions | What the steps teach |
|---|---|---|
| [`reduction`](src/reduction.cu) — sum of 32M floats | interleaved → sequential addressing → grid-stride + warp shuffle → `cub::DeviceReduce` baseline | warp divergence, shared-memory bank conflicts, `__shfl_down_sync`, memory bandwidth as the limit, how close hand-written code gets to the library |
| [`matmul`](src/matmul.cu) — 1024³ matrix multiply | fp32 naive → shared-memory tiled → **register-blocked 4×4** → **fp16 tensor cores (WMMA)** → **int8 `__dp4a`** | data reuse through tiling, padding against bank conflicts, register blocking, tensor cores with fp32 accumulation, quantized INT8 inference with 4-way packed dot products |
| [`softmax`](src/softmax.cu) — 4096 × 4096, row-wise | thread per row (3 passes) → block per row with **online softmax** → warp per row | coalesced loads, single-pass max + sum (the trick behind FlashAttention), numerically safe merging, butterfly `__shfl_xor_sync` |

Every kernel is checked against a CPU reference before its time is printed
(`PASS` / `FAIL`). Integer matmul must match the CPU exactly; the tensor-core
matmul is checked against a CPU product of the same fp16-rounded inputs.

## Build and run

Needs an NVIDIA GPU (Turing / sm_75 or newer for the tensor-core matmul), the
CUDA Toolkit (11.0+, which includes CUB) and a C++17 compiler.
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

Measured on: _pending — run `make run`, then `python3 tools/results_to_md.py`
prints this table filled in from `results/`_

| Kernel | Version | Time (ms) | Throughput |
|---|---|---|---|
| reduction | v1 interleaved | | GB/s |
| reduction | v2 sequential | | GB/s |
| reduction | v3 shuffle | | GB/s |
| reduction | cub::DeviceReduce | | GB/s |
| matmul | fp32 naive | | GFLOP/s |
| matmul | fp32 tiled | | GFLOP/s |
| matmul | fp32 register-blocked 4×4 | | GFLOP/s |
| matmul | fp16 tensor cores (WMMA) | | GFLOP/s |
| matmul | int8 dp4a | | GOP/s |
| softmax | naive | | GB/s |
| softmax | fused online (block/row) | | GB/s |
| softmax | online (warp/row) | | GB/s |

Reductions and softmax are limited by memory bandwidth, so compare their GB/s
with your GPU's peak. Matmul is limited by compute.

## Continuous integration

[`cuda-compile.yml`](../.github/workflows/cuda-compile.yml) compiles every
kernel for `sm_75`, `sm_86` and `sm_89` on each push, with warnings treated as
errors. GitHub's runners have no GPU, so benchmarks are run on real hardware.

## Next

- Compare matmul against cuBLAS and profile each version with Nsight Compute
- Vectorised `float4` loads and double-buffered shared memory in the
  register-blocked matmul
- Tensor-core matmul that stages tiles in shared memory before the WMMA loads
- Wrap the fused softmax and int8 matmul as a PyTorch extension

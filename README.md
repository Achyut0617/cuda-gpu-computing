# CUDA & GPU Computing

GPU programming with CUDA: writing kernels, organising threads and blocks, moving
data between host and device, and measuring the speed-up over the CPU. This repo
holds the CUDA projects I build and the open-source GPU codebases I study.

Each project is a standalone folder, merged here with its full commit history.

## Projects

| Folder | Project | What it shows | Stack | Original repo |
|---|---|---|---|---|
| [`cuda-signal-processing/`](cuda-signal-processing) | GPU moving-average filter over 500 signals × 10,000 samples (5 M samples) | One thread per sample, 256-thread blocks, one host→device and one device→host copy for the whole batch, CUDA error checks, before/after output | CUDA C++, C++17, nvcc, Make | [cuda-signal-processing](https://github.com/Achyut0617/cuda-signal-processing) |
| [`cuda-kernel-benchmarks/`](cuda-kernel-benchmarks) | Reduction, matrix multiply (fp32 and INT8 `dp4a`) and softmax, each written 2–3 ways and benchmarked | Warp shuffles, shared-memory tiling, bank-conflict padding, INT8 quantized matmul, online softmax, CPU-checked results | CUDA C++, C++17, nvcc, Make | — |

## Open-source GPU codebases I study

Large open-source GPU projects I read, build and experiment with. They are other
people's work, included as git submodules in [`third_party/`](third_party): each
folder points to the original project at a pinned commit, and the authors' history
stays in their repos.

| Folder | Project | Licence | What it is |
|---|---|---|---|
| [`third_party/cuda-quantum`](https://github.com/NVIDIA/cuda-quantum) | [NVIDIA/cuda-quantum](https://github.com/NVIDIA/cuda-quantum) | Apache-2.0 | C++ and Python programming model for hybrid quantum-classical workflows on GPUs |
| [`third_party/colibri`](https://github.com/JustVugg/colibri) | [JustVugg/colibri](https://github.com/JustVugg/colibri) | Apache-2.0 | Pure-C engine that runs large mixture-of-experts LLMs on consumer hardware by streaming experts from disk |

To download them as well:

```bash
git clone --recurse-submodules https://github.com/Achyut0617/cuda-gpu-computing.git
# or, in an existing clone:
git submodule update --init third_party/colibri                 # small
git submodule update --init --depth 1 third_party/cuda-quantum  # large: shallow is enough
```

## Roadmap

Next CUDA projects, one folder each:

- Prefix sums (scan) and histograms
- Matmul vs cuBLAS, profiled with Nsight Compute; tensor-core matmul with WMMA
- Image convolution with constant and texture memory
- Streams and asynchronous copies to overlap transfer and compute
- A custom CUDA kernel called from PyTorch

## Build a project

Requires an NVIDIA GPU, the CUDA Toolkit and a C++17 compiler.

```bash
cd cuda-signal-processing
make
./signal_processor data/input data/output 5
```

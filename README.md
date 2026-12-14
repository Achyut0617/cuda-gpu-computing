# CUDA & GPU Computing

GPU programming with CUDA: writing kernels, organising threads and blocks, moving
data between host and device, and measuring the speed-up over the CPU. This repo
holds the CUDA projects I build and links the GPU codebases I study.

Each project is a standalone folder, merged here with its full commit history.

## Projects

| Folder | Project | What it shows | Stack | Original repo |
|---|---|---|---|---|
| [`cuda-signal-processing/`](cuda-signal-processing) | GPU moving-average filter over 500 signals × 10,000 samples (5 M samples) | One thread per sample, 256-thread blocks, one host→device and one device→host copy for the whole batch, CUDA error checks, before/after output | CUDA C++, C++17, nvcc, Make | [cuda-signal-processing](https://github.com/Achyut0617/cuda-signal-processing) |

## Codebases I study

Large open-source GPU projects I keep forks of to read and experiment with. They are
other people's work, so they are linked rather than copied here.

| Fork | Upstream | Why it's interesting |
|---|---|---|
| [cuda-quantum](https://github.com/Achyut0617/cuda-quantum) | [NVIDIA/cuda-quantum](https://github.com/NVIDIA/cuda-quantum) | C++/Python programming model for hybrid quantum-classical workflows on GPUs |
| [colibri](https://github.com/Achyut0617/colibri) | [JustVugg/colibri](https://github.com/JustVugg/colibri) | Pure-C engine that runs large mixture-of-experts LLMs on consumer hardware by streaming experts from disk |

## Roadmap

Next CUDA projects, one folder each:

- Reductions and prefix sums: shared memory, warp shuffles, bank conflicts
- Tiled matrix multiplication, profiled with Nsight Compute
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

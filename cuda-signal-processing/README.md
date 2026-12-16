# CUDA Signal Processing

## Project Description

This project implements GPU-accelerated signal processing using CUDA.

The application processes a large collection of CSV-based signals using a
CUDA moving-average filtering kernel. Each signal contains 10,000 samples,
and the application processes 500 signals, resulting in 5,000,000 samples.

## CUDA Implementation

The moving-average operation is implemented as a CUDA kernel.

All signals are read first and packed back to back into one array, with an
offsets array marking where each signal starts. The whole batch goes to the
GPU in one host-to-device copy and comes back in one device-to-host copy,
instead of a copy pair per file.

Each CUDA thread processes one sample of the batch. Threads are organized
into blocks of 256 threads. A thread finds which signal its sample belongs to
with a binary search over the offsets, then averages the neighbouring samples
inside the window, clipped so it never crosses into the next signal.

Every output is checked against a CPU implementation of the same filter, and
the program exits with status 1 if they differ.

## Dataset

The test dataset contains:

- 500 CSV signal files
- 10,000 samples per signal
- 5,000,000 total samples
- Window size: 5

The signals consist of multiple sinusoidal components and Gaussian noise.

## Project Structure

```text
cuda-signal-processing/
├── src/
│   ├── main.cu              reads, packs, checks and writes the signals
│   ├── signal_processor.cu  GPU batch: copies, kernel, timing
│   ├── signal_processor.cuh
│   ├── batch_window.h       per-sample window code (GPU and host)
│   ├── signal_reference.h   CPU reference filter
│   └── csv_io.h             CSV reading and writing
├── tests/
│   └── test_host.cpp        host unit tests (no GPU needed)
├── tools/
│   └── generate_signals.py  seeded dataset generator
├── data/
│   ├── input/
│   └── output/
├── results/
├── screenshots/
├── Makefile
├── run.sh
└── README.md
```

## Generate the data

The dataset is not stored in git. Create it (standard-library Python, fixed seed):

```bash
python3 tools/generate_signals.py   # 500 signals x 10,000 samples -> data/input
```

## Requirements

- NVIDIA GPU
- CUDA Toolkit
- C++17 compatible compiler

## Build

```bash
make
```

Or:

```bash
nvcc -O3 -std=c++17 -arch=sm_86 src/main.cu src/signal_processor.cu -o signal_processor
```

Set `ARCH` to your GPU generation (`make ARCH=sm_75` for RTX 20 / GTX 16,
`sm_89` for RTX 40).

## Test

The CSV reader/writer, the CPU reference filter and the per-sample batch
logic that the kernel runs are unit-tested on the host:

```bash
make test
```

## Run

```bash
./signal_processor data/input data/output 5
```

The final argument specifies the moving-average window size.

## Example Result

From the first version, which copied each file to the GPU separately; the
batched version also prints the copy times on their own.

```text
========================================
CUDA SIGNAL PROCESSING
========================================
Files processed: 500
Total samples: 5000000
Window size: 5
CUDA threads/block: 256
Total GPU kernel time: 6.75738 ms
Total execution time: 4.72121 seconds
========================================
```

## Results

The CUDA implementation successfully processed 500 signal files containing
5 million total samples.

The GPU kernel execution time for the demonstrated run was approximately
6.76 ms.

## Lessons Learned

This project provided practical experience with CUDA kernel development,
GPU memory allocation, host-to-device and device-to-host memory transfers,
CUDA thread organization, GPU timing, and processing large collections of
data.

One important observation was that total application execution time was
higher than kernel execution time because the application also performs
CSV file I/O and host-side processing.

## Error Handling

CUDA API calls are checked using CUDA error checking. Kernel launch errors
are also checked to help identify GPU execution problems.

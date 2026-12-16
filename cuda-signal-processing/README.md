# CUDA Signal Processing

## Project Description

This project implements GPU-accelerated signal processing using CUDA.

The application processes a large collection of CSV-based signals using a
CUDA moving-average filtering kernel. Each signal contains 10,000 samples,
and the application processes 500 signals, resulting in 5,000,000 samples.

## CUDA Implementation

The moving-average operation is implemented as a CUDA kernel.

Each CUDA thread processes one signal sample. Threads are organized into
blocks of 256 threads.

For every sample, the kernel calculates the average of neighboring samples
within the specified window.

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
│   ├── main.cu
│   ├── signal_processor.cu
│   └── signal_processor.cuh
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
nvcc -std=c++17 src/main.cu src/signal_processor.cu -o signal_processor
```

## Run

```bash
./signal_processor data/input data/output 5
```

The final argument specifies the moving-average window size.

## Example Result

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

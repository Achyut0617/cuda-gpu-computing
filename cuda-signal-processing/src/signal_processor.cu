#include "signal_processor.cuh"

#include <cuda_runtime.h>

#include <iostream>
#include <stdexcept>

#define CUDA_CHECK(call)                                      \
  do {                                                        \
    cudaError_t error = (call);                               \
    if (error != cudaSuccess) {                               \
      std::cerr << "CUDA Error: " << cudaGetErrorString(error) \
                << " at line " << __LINE__ << "\n";           \
      throw std::runtime_error(cudaGetErrorString(error));    \
    }                                                         \
  } while (0)

namespace {

constexpr int kThreadsPerBlock = 256;

// Index of the signal that sample i belongs to: the largest s with
// offsets[s] <= i. Binary search, about log2(500) = 9 steps.
__device__ int find_signal(const int* offsets, int num_signals, int i) {
  int lo = 0, hi = num_signals;  // offsets[lo] <= i < offsets[hi]
  while (hi - lo > 1) {
    int mid = (lo + hi) / 2;
    if (offsets[mid] <= i) lo = mid; else hi = mid;
  }
  return lo;
}

// One thread per sample of the whole batch. The window is clipped to the
// sample's own signal and the average is over the samples inside it.
__global__ void moving_average_kernel(const float* input,
                                      float* output,
                                      const int* offsets,
                                      int num_signals,
                                      int total,
                                      int half_window) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= total) return;

  int s = find_signal(offsets, num_signals, index);
  int first = max(offsets[s], index - half_window);
  int last = min(offsets[s + 1] - 1, index + half_window);

  float sum = 0.0f;
  for (int j = first; j <= last; ++j) sum += input[j];
  output[index] = sum / static_cast<float>(last - first + 1);
}

float elapsed(cudaEvent_t a, cudaEvent_t b) {
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
  return ms;
}

}  // namespace

BatchTimes process_batch(const float* h_input,
                         float* h_output,
                         const int* offsets,
                         int num_signals,
                         int window_size) {
  const int total = offsets[num_signals];
  const size_t bytes = static_cast<size_t>(total) * sizeof(float);
  const size_t offset_bytes = static_cast<size_t>(num_signals + 1) * sizeof(int);

  float* d_input = nullptr;
  float* d_output = nullptr;
  int* d_offsets = nullptr;
  CUDA_CHECK(cudaMalloc(&d_input, bytes));
  CUDA_CHECK(cudaMalloc(&d_output, bytes));
  CUDA_CHECK(cudaMalloc(&d_offsets, offset_bytes));

  cudaEvent_t ev[4];
  for (auto& e : ev) CUDA_CHECK(cudaEventCreate(&e));

  // One copy in and one copy out for the whole batch, instead of one pair
  // per file: each cudaMemcpy has a fixed cost of several microseconds.
  CUDA_CHECK(cudaEventRecord(ev[0]));
  CUDA_CHECK(cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_offsets, offsets, offset_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaEventRecord(ev[1]));

  const int blocks = (total + kThreadsPerBlock - 1) / kThreadsPerBlock;
  moving_average_kernel<<<blocks, kThreadsPerBlock>>>(
      d_input, d_output, d_offsets, num_signals, total, window_size / 2);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventRecord(ev[2]));

  CUDA_CHECK(cudaMemcpy(h_output, d_output, bytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaEventRecord(ev[3]));
  CUDA_CHECK(cudaEventSynchronize(ev[3]));

  BatchTimes t;
  t.h2d_ms = elapsed(ev[0], ev[1]);
  t.kernel_ms = elapsed(ev[1], ev[2]);
  t.d2h_ms = elapsed(ev[2], ev[3]);

  for (auto& e : ev) CUDA_CHECK(cudaEventDestroy(e));
  CUDA_CHECK(cudaFree(d_input));
  CUDA_CHECK(cudaFree(d_output));
  CUDA_CHECK(cudaFree(d_offsets));
  return t;
}

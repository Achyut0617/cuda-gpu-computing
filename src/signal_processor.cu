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

__global__ void moving_average_kernel(const float* input,
                                      float* output,
                                      int size,
                                      int window_size) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;

  if (index >= size) {
    return;
  }

  int half_window = window_size / 2;

  float sum = 0.0f;
  int count = 0;

  for (int offset = -half_window;
       offset <= half_window;
       ++offset) {

    int neighbor = index + offset;

    if (neighbor >= 0 && neighbor < size) {
      sum += input[neighbor];
      ++count;
    }
  }

  output[index] = sum / count;
}

float process_signal(const float* h_input,
                     float* h_output,
                     int size,
                     int window_size) {
  float* d_input = nullptr;
  float* d_output = nullptr;

  size_t bytes = size * sizeof(float);

  CUDA_CHECK(cudaMalloc(&d_input, bytes));
  CUDA_CHECK(cudaMalloc(&d_output, bytes));

  CUDA_CHECK(cudaMemcpy(
      d_input,
      h_input,
      bytes,
      cudaMemcpyHostToDevice));

  int threads_per_block = 256;
  int blocks =
      (size + threads_per_block - 1) / threads_per_block;

  cudaEvent_t start;
  cudaEvent_t stop;

  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  CUDA_CHECK(cudaEventRecord(start));

  moving_average_kernel<<<blocks, threads_per_block>>>(
      d_input,
      d_output,
      size,
      window_size);

  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));

  float milliseconds = 0.0f;

  CUDA_CHECK(cudaEventElapsedTime(
      &milliseconds,
      start,
      stop));

  CUDA_CHECK(cudaMemcpy(
      h_output,
      d_output,
      bytes,
      cudaMemcpyDeviceToHost));

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));

  CUDA_CHECK(cudaFree(d_input));
  CUDA_CHECK(cudaFree(d_output));

  return milliseconds;
}
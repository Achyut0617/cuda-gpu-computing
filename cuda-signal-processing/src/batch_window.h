// Per-sample logic of the batched moving-average kernel, written once and
// compiled for both the GPU (nvcc) and the host (g++), so the host unit
// tests check exactly the code the kernel runs.
#ifndef BATCH_WINDOW_H_
#define BATCH_WINDOW_H_

#ifdef __CUDACC__
#define SP_HD __host__ __device__ __forceinline__
#else
#define SP_HD inline
#endif

// Index of the signal that sample i belongs to: the largest s with
// offsets[s] <= i. Binary search, about log2(500) = 9 steps.
SP_HD int FindSignal(const int* offsets, int num_signals, int i) {
  int lo = 0, hi = num_signals;  // offsets[lo] <= i < offsets[hi]
  while (hi - lo > 1) {
    int mid = (lo + hi) / 2;
    if (offsets[mid] <= i) lo = mid; else hi = mid;
  }
  return lo;
}

// Moving average of packed sample i: the window is clipped to the sample's
// own signal and the sum is divided by the number of samples inside it.
SP_HD float BatchedAverage(const float* input, const int* offsets,
                           int num_signals, int i, int half_window) {
  const int s = FindSignal(offsets, num_signals, i);
  const int first = offsets[s] > i - half_window ? offsets[s] : i - half_window;
  const int end = offsets[s + 1] - 1;
  const int last = end < i + half_window ? end : i + half_window;
  float sum = 0.0f;
  for (int j = first; j <= last; ++j) sum += input[j];
  return sum / static_cast<float>(last - first + 1);
}

#undef SP_HD
#endif  // BATCH_WINDOW_H_

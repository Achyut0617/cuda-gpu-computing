// CPU reference for the moving-average filter, used to check the GPU output.
// Plain C++ (no CUDA), so it can also be unit-tested on machines without a GPU.
#ifndef SIGNAL_REFERENCE_H_
#define SIGNAL_REFERENCE_H_

#include <cmath>
#include <cstddef>
#include <vector>

// Centred moving average with an odd window. Near the ends of the signal the
// window is clipped and the average is taken over the samples that exist,
// which is what the GPU kernel does.
inline std::vector<float> MovingAverageCpu(const std::vector<float>& in,
                                           int window_size) {
  const int n = static_cast<int>(in.size());
  const int half = window_size / 2;
  std::vector<float> out(in.size());
  for (int i = 0; i < n; ++i) {
    float sum = 0.0f;
    int count = 0;
    for (int j = i - half; j <= i + half; ++j) {
      if (j >= 0 && j < n) {
        sum += in[j];
        ++count;
      }
    }
    out[i] = sum / static_cast<float>(count);
  }
  return out;
}

// Largest absolute difference between two equally long signals.
inline double MaxAbsDiff(const std::vector<float>& a,
                         const std::vector<float>& b) {
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
    double d = std::fabs(static_cast<double>(a[i]) - b[i]);
    if (d > worst) worst = d;
  }
  return worst;
}

#endif  // SIGNAL_REFERENCE_H_

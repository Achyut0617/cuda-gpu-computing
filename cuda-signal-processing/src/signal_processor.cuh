#ifndef SIGNAL_PROCESSOR_CUH_
#define SIGNAL_PROCESSOR_CUH_

// Where the time of one GPU batch went, in milliseconds.
struct BatchTimes {
  float h2d_ms = 0.f;     // host -> device copy of every signal
  float kernel_ms = 0.f;  // the moving-average kernel
  float d2h_ms = 0.f;     // device -> host copy of every result
};

// Filters many signals in one go. The signals are packed back to back in
// h_input; signal s occupies [offsets[s], offsets[s + 1]), so offsets has
// num_signals + 1 entries, starting at 0. The window never crosses from one
// signal into the next.
BatchTimes process_batch(const float* h_input,
                         float* h_output,
                         const int* offsets,
                         int num_signals,
                         int window_size);

#endif  // SIGNAL_PROCESSOR_CUH_

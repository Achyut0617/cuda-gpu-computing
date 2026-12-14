#ifndef SIGNAL_PROCESSOR_CUH_
#define SIGNAL_PROCESSOR_CUH_

float process_signal(const float* h_input,
                     float* h_output,
                     int size,
                     int window_size);

#endif  // SIGNAL_PROCESSOR_CUH_
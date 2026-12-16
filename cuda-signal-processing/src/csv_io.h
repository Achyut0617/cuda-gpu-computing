// Reading and writing signals as text. A file holds numbers separated by
// commas and/or whitespace (one per line, or all on one line); both layouts
// are read the same way. Plain C++, so it can be unit-tested without a GPU.
#ifndef CSV_IO_H_
#define CSV_IO_H_

#include <fstream>
#include <iostream>
#include <string>
#include <vector>

inline std::vector<float> ReadCsv(const std::string& filename) {
  std::vector<float> signal;
  std::ifstream file(filename);

  if (!file.is_open()) {
    std::cerr << "Error: Could not open " << filename << "\n";
    return signal;
  }

  float value;

  while (file >> value) {
    signal.push_back(value);

    if (file.peek() == ',') {
      file.ignore();
    }
  }

  return signal;
}

inline void WriteCsv(const std::string& filename,
              const std::vector<float>& signal) {
  std::ofstream file(filename);

  if (!file.is_open()) {
    std::cerr << "Error: Could not create " << filename << "\n";
    return;
  }

  for (size_t i = 0; i < signal.size(); ++i) {
    file << signal[i];

    if (i + 1 < signal.size()) {
      file << ",";
    }
  }

  file << "\n";
}

#endif  // CSV_IO_H_

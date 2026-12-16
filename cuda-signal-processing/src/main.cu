#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "signal_processor.cuh"
#include "signal_reference.h"

namespace fs = std::filesystem;

std::vector<float> ReadCsv(const std::string& filename) {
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

void WriteCsv(const std::string& filename,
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

int main(int argc, char* argv[]) {
  if (argc != 4) {
    std::cout << "Usage: ./signal_processor "
              << "<input_directory> "
              << "<output_directory> "
              << "<window_size>\n";
    return 1;
  }

  const std::string input_dir = argv[1];
  const std::string output_dir = argv[2];
  const int window_size = std::stoi(argv[3]);

  if (window_size <= 0 || window_size % 2 == 0) {
    std::cerr << "Error: Window size must be a positive odd number.\n";
    return 1;
  }

  if (!fs::exists(input_dir)) {
    std::cerr << "Error: Input directory does not exist: "
              << input_dir << "\n";
    return 1;
  }

  fs::create_directories(output_dir);

  int processed_files = 0;
  long long total_samples = 0;
  double total_gpu_time = 0.0;
  double max_diff = 0.0;

  auto start_time = std::chrono::high_resolution_clock::now();

  for (const auto& entry : fs::directory_iterator(input_dir)) {
    if (!entry.is_regular_file()) {
      continue;
    }

    if (entry.path().extension() != ".csv") {
      continue;
    }

    std::vector<float> input =
        ReadCsv(entry.path().string());

    if (input.empty()) {
      std::cerr << "Skipping empty file: "
                << entry.path().filename().string() << "\n";
      continue;
    }

    std::vector<float> output(input.size());

    float gpu_time = process_signal(
        input.data(),
        output.data(),
        static_cast<int>(input.size()),
        window_size);

    total_gpu_time += gpu_time;

    // Same filter on the CPU; float sums in a different order can differ in
    // the last bits, so allow a small tolerance.
    const double diff = MaxAbsDiff(output, MovingAverageCpu(input, window_size));
    if (diff > max_diff) max_diff = diff;

    std::string output_file =
        output_dir + "/" +
        entry.path().filename().string();

    WriteCsv(output_file, output);

    ++processed_files;
    total_samples += static_cast<long long>(input.size());

    if (processed_files % 50 == 0) {
      std::cout << "Processed "
                << processed_files
                << " files\n";
    }
  }

  auto end_time = std::chrono::high_resolution_clock::now();

  double total_time =
      std::chrono::duration<double>(
          end_time - start_time)
          .count();

  std::cout << "\n";
  std::cout << "========================================\n";
  std::cout << "CUDA SIGNAL PROCESSING\n";
  std::cout << "========================================\n";
  std::cout << "Files processed: "
            << processed_files << "\n";
  std::cout << "Total samples: "
            << total_samples << "\n";
  std::cout << "Window size: "
            << window_size << "\n";
  std::cout << "CUDA threads/block: "
            << 256 << "\n";
  std::cout << "Total GPU kernel time: "
            << total_gpu_time << " ms\n";
  std::cout << "Total execution time: "
            << total_time << " seconds\n";
  std::cout << "Max |GPU - CPU|: "
            << max_diff << "\n";
  const bool ok = max_diff < 1e-5;
  std::cout << "CPU check: "
            << (ok ? "PASS" : "FAIL") << "\n";
  std::cout << "========================================\n";

  return ok ? 0 : 1;
}
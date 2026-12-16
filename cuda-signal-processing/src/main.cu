#include <algorithm>
#include <chrono>
#include <climits>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "csv_io.h"
#include "signal_processor.cuh"
#include "signal_reference.h"

namespace fs = std::filesystem;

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

  auto start_time = std::chrono::high_resolution_clock::now();

  // Read every signal first and pack them back to back, so the GPU gets the
  // whole batch in one copy. Files are sorted so runs are repeatable.
  std::vector<fs::path> files;
  for (const auto& entry : fs::directory_iterator(input_dir)) {
    if (entry.is_regular_file() && entry.path().extension() == ".csv") {
      files.push_back(entry.path());
    }
  }
  std::sort(files.begin(), files.end());

  std::vector<fs::path> names;
  std::vector<float> packed;
  std::vector<int> offsets = {0};
  for (const auto& path : files) {
    std::vector<float> signal = ReadCsv(path.string());
    if (signal.empty()) {
      std::cerr << "Skipping empty file: " << path.filename().string() << "\n";
      continue;
    }
    if (packed.size() + signal.size() > static_cast<size_t>(INT_MAX)) {
      std::cerr << "Error: batch is larger than " << INT_MAX << " samples\n";
      return 1;
    }
    packed.insert(packed.end(), signal.begin(), signal.end());
    offsets.push_back(static_cast<int>(packed.size()));
    names.push_back(path.filename());
  }

  const int processed_files = static_cast<int>(names.size());
  const long long total_samples = static_cast<long long>(packed.size());
  if (processed_files == 0) {
    std::cerr << "Error: no non-empty .csv files in " << input_dir << "\n";
    return 1;
  }

  std::vector<float> filtered(packed.size());
  const BatchTimes times = process_batch(packed.data(), filtered.data(),
                                         offsets.data(), processed_files,
                                         window_size);

  // Check each signal against the CPU filter and write it out.
  double max_diff = 0.0;
  for (int s = 0; s < processed_files; ++s) {
    std::vector<float> in(packed.begin() + offsets[s], packed.begin() + offsets[s + 1]);
    std::vector<float> out(filtered.begin() + offsets[s], filtered.begin() + offsets[s + 1]);
    const double diff = MaxAbsDiff(out, MovingAverageCpu(in, window_size));
    if (diff > max_diff) max_diff = diff;
    WriteCsv((fs::path(output_dir) / names[s]).string(), out);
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
  std::cout << "Host -> device copy: "
            << times.h2d_ms << " ms\n";
  std::cout << "GPU kernel time: "
            << times.kernel_ms << " ms\n";
  std::cout << "Device -> host copy: "
            << times.d2h_ms << " ms\n";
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
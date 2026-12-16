// Host-side unit tests: CSV reading/writing and the CPU reference filter.
// No GPU needed:  make test
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "../src/csv_io.h"
#include "../src/signal_reference.h"

static int failures = 0;

#define EXPECT(cond)                                                     \
  do {                                                                   \
    if (!(cond)) {                                                       \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++failures;                                                        \
    }                                                                    \
  } while (0)

static bool Near(float a, float b, float tol = 1e-6f) {
  return (a > b ? a - b : b - a) <= tol;
}

static void TestWindowOneIsIdentity() {
  std::vector<float> in = {1.f, -2.f, 3.5f, 0.f};
  EXPECT(MovingAverageCpu(in, 1) == in);
}

static void TestInteriorAndClippedEdges() {
  std::vector<float> in = {1.f, 2.f, 3.f, 4.f, 5.f};
  auto out = MovingAverageCpu(in, 3);
  EXPECT(Near(out[0], 1.5f));  // (1+2)/2: window clipped at the start
  EXPECT(Near(out[1], 2.0f));
  EXPECT(Near(out[2], 3.0f));
  EXPECT(Near(out[3], 4.0f));
  EXPECT(Near(out[4], 4.5f));  // (4+5)/2: clipped at the end
}

static void TestWindowWiderThanSignal() {
  std::vector<float> in = {2.f, 4.f, 6.f};
  auto out = MovingAverageCpu(in, 9);
  for (float v : out) EXPECT(Near(v, 4.f));
}

static void TestConstantSignalUnchanged() {
  std::vector<float> in(100, 7.25f);
  for (float v : MovingAverageCpu(in, 11)) EXPECT(Near(v, 7.25f));
}

static void TestMaxAbsDiff() {
  EXPECT(MaxAbsDiff({1.f, 2.f, 3.f}, {1.f, 2.5f, 2.f}) == 1.0);
  EXPECT(MaxAbsDiff({}, {}) == 0.0);
}

static void TestCsvRoundTripAndLayouts() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "sigproc_test";
  fs::create_directories(dir);

  const std::vector<float> values = {0.5f, -1.25f, 3e-3f, 42.f};
  const std::string path = (dir / "row.csv").string();
  WriteCsv(path, values);
  EXPECT(ReadCsv(path) == values);

  const std::string column = (dir / "column.csv").string();
  {
    std::ofstream f(column);
    f << "0.5\n-1.25\n0.003\n42\n";
  }
  EXPECT(ReadCsv(column) == values);

  EXPECT(ReadCsv((dir / "missing.csv").string()).empty());
  fs::remove_all(dir);
}

int main() {
  TestWindowOneIsIdentity();
  TestInteriorAndClippedEdges();
  TestWindowWiderThanSignal();
  TestConstantSignalUnchanged();
  TestMaxAbsDiff();
  TestCsvRoundTripAndLayouts();
  if (failures) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  std::printf("all host tests passed\n");
  return 0;
}

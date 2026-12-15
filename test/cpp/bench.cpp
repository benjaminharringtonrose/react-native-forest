// Single-threaded throughput benchmark: bench <model> <rows> [features]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "ForestModel.h"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: bench <model> <rows>\n");
    return 2;
  }
  auto m = forest::loadModelFromFile(argv[1]);
  const size_t rows = std::strtoul(argv[2], nullptr, 10);
  const size_t nf = static_cast<size_t>(m->numFeatures);
  std::mt19937 rng(7);
  std::normal_distribution<double> nd;
  std::vector<double> x(rows * nf);
  for (auto& v : x) v = nd(rng);
  std::vector<double> out(rows * static_cast<size_t>(m->numGroups));
  forest::PredictOptions o;
  o.numThreads = 1;
  m->predict(x.data(), rows, nf, o, out.data());  // warm up
  double best = 1e30;
  for (int rep = 0; rep < 5; ++rep) {
    auto t0 = std::chrono::steady_clock::now();
    m->predict(x.data(), rows, nf, o, out.data());
    auto t1 = std::chrono::steady_clock::now();
    best = std::min(best, std::chrono::duration<double>(t1 - t0).count());
  }
  std::vector<float> xf(x.begin(), x.end());
  double bestF32 = 1e30;
  for (int rep = 0; rep < 5; ++rep) {
    auto t0 = std::chrono::steady_clock::now();
    m->predict(xf.data(), rows, nf, o, out.data());
    auto t1 = std::chrono::steady_clock::now();
    bestF32 = std::min(bestF32, std::chrono::duration<double>(t1 - t0).count());
  }
  std::vector<double> one(static_cast<size_t>(m->numGroups));
  auto t0 = std::chrono::steady_clock::now();
  const int singles = 20000;
  for (int i = 0; i < singles; ++i) m->predict(x.data() + (i % rows) * nf, 1, nf, o, one.data());
  auto t1 = std::chrono::steady_clock::now();
  std::printf("%s: %zu trees, batch %zu rows: %.1f ms (%.2f us/row; float32 input %.2f us/row); single-row: %.2f us\n",
              forest::formatName(m->format), m->numTrees(), rows, best * 1e3, best * 1e6 / rows, bestF32 * 1e6 / rows,
              std::chrono::duration<double, std::micro>(t1 - t0).count() / singles);
}

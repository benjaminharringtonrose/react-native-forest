// Checks react-native-forest's C++ core against predictions recorded from the
// reference XGBoost / LightGBM libraries (see scripts/generate_fixtures.py).
#include <dirent.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ForestModel.h"
#include "JsonValue.h"

using namespace forest;

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond, ...)                                          \
  do {                                                            \
    ++g_checks;                                                   \
    if (!(cond)) {                                                \
      ++g_failures;                                               \
      std::fprintf(stderr, "  FAIL %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                          \
      std::fprintf(stderr, "\n");                                 \
    }                                                             \
  } while (0)

static std::string readFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

static std::vector<double> flatten(const Value& rows, size_t& cols) {
  std::vector<double> out;
  cols = 0;
  for (size_t r = 0; r < rows.size(); ++r) {
    const Value& row = rows.at(r);
    if (r == 0) cols = row.size();
    for (size_t c = 0; c < row.size(); ++c) {
      double v = row.type() == Value::Type::NumberArray ? row.numberAt(c)
                 : row.at(c).isNull()                   ? std::numeric_limits<double>::quiet_NaN()
                                                        : row.at(c).number();
      out.push_back(v);
    }
  }
  return out;
}

static bool close(double a, double b, double rtol, double atol) {
  if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
  return std::fabs(a - b) <= atol + rtol * std::fabs(b);
}

static void compare(const std::string& what, const std::vector<double>& got, const std::vector<double>& want,
                    double rtol, double atol) {
  CHECK(got.size() == want.size(), "%s: size %zu != %zu", what.c_str(), got.size(), want.size());
  if (got.size() != want.size()) return;
  size_t bad = 0;
  double worst = 0;
  size_t worstIdx = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    if (!close(got[i], want[i], rtol, atol)) {
      ++bad;
      double d = std::fabs(got[i] - want[i]);
      if (d >= worst) {
        worst = d;
        worstIdx = i;
      }
    }
  }
  CHECK(bad == 0, "%s: %zu/%zu mismatches, worst at %zu: got %.9g want %.9g", what.c_str(), bad, got.size(), worstIdx,
        got[worstIdx], want[worstIdx]);
}

static void runCase(const std::string& dir, const std::string& file) {
  const std::string json = readFile(dir + "/" + file);
  const Value c = parseJson(json.data(), json.size());
  const std::string name = c["name"].string();
  std::printf("%-28s ", name.c_str());

  std::shared_ptr<Model> m;
  try {
    m = loadModelFromFile(dir + "/" + c["model"].string());
  } catch (const std::exception& e) {
    CHECK(false, "%s: load failed: %s", name.c_str(), e.what());
    std::printf("load failed\n");
    return;
  }
  CHECK(std::string(formatName(m->format)) == c["format"].string(), "%s: format", name.c_str());

  size_t cols = 0, predCols = 0, rawCols = 0, leafCols = 0;
  const std::vector<double> x = flatten(c["input"], cols);
  const size_t rows = c["input"].size();
  const std::vector<double> wantPred = flatten(c["predict"], predCols);
  const std::vector<double> wantRaw = flatten(c["raw"], rawCols);
  const std::vector<double> wantLeaf = flatten(c["leaf"], leafCols);
  CHECK(static_cast<size_t>(m->numFeatures) == cols, "%s: numFeatures %d != %zu", name.c_str(), m->numFeatures, cols);

  PredictOptions opts;
  if (const Value* it = c.find("iterations")) opts.iterationEnd = static_cast<int32_t>(it->number());

  // XGBoost computes in float32, so allow ~1e-5 relative error there.
  const double rtol = m->format == ModelFormat::XGBoost ? 2e-5 : 1e-9;
  const double atol = m->format == ModelFormat::XGBoost ? 2e-6 : 1e-12;

  std::vector<double> pred(rows * static_cast<size_t>(m->outputsPerRow(opts)));
  m->predict(x.data(), rows, cols, opts, pred.data());
  compare(name + " predict", pred, wantPred, rtol, atol);

  PredictOptions rawOpts = opts;
  rawOpts.rawScore = true;
  std::vector<double> raw(rows * static_cast<size_t>(m->outputsPerRow(rawOpts)));
  m->predict(x.data(), rows, cols, rawOpts, raw.data());
  compare(name + " raw", raw, wantRaw, rtol, atol);

  std::vector<double> leaf(rows * m->leafCount(opts));
  m->predictLeaf(x.data(), rows, cols, opts, leaf.data());
  compare(name + " leaf", leaf, wantLeaf, 0, 0);

  // float32 input path.
  std::vector<float> xf(x.begin(), x.end());
  std::vector<double> predF(pred.size());
  m->predict(xf.data(), rows, cols, opts, predF.data());
  if (m->format == ModelFormat::XGBoost) {
    compare(name + " predict(float32)", predF, wantPred, rtol, atol);
  }

  // Multi-threaded path must be bit-identical.
  PredictOptions mt = opts;
  mt.numThreads = 4;
  std::vector<double> predMt(pred.size());
  m->predict(x.data(), rows, cols, mt, predMt.data());
  compare(name + " predict(threads=4)", predMt, pred, 0, 0);

  // Every tree through the pointer layout, then every tree through the dense
  // layout: both must match the reference.
  for (int32_t denseDepth : {0, 64}) {
    auto copy = std::make_shared<Model>(*m);
    copy->compile(denseDepth);
    std::vector<double> p2(pred.size()), l2(leaf.size());
    copy->predict(x.data(), rows, cols, opts, p2.data());
    copy->predictLeaf(x.data(), rows, cols, opts, l2.data());
    const std::string tag = denseDepth == 0 ? " (pointer layout)" : " (dense layout)";
    compare(name + " predict" + tag, p2, wantPred, rtol, atol);
    compare(name + " leaf" + tag, l2, wantLeaf, 0, 0);
  }

  // Row by row (small-batch path, interleaves trees) must match the batch.
  {
    const size_t per = static_cast<size_t>(m->outputsPerRow(opts));
    std::vector<double> single(pred.size());
    for (size_t r = 0; r < rows; ++r) m->predict(x.data() + r * cols, 1, cols, opts, single.data() + r * per);
    compare(name + " predict(row by row)", single, pred, 0, 0);
  }

  // Wider stride (e.g. a row with extra trailing columns) must be honored.
  std::vector<double> wide(rows * (cols + 3), 123.0);
  for (size_t r = 0; r < rows; ++r)
    for (size_t j = 0; j < cols; ++j) wide[r * (cols + 3) + j] = x[r * cols + j];
  std::vector<double> predWide(pred.size());
  m->predict(wide.data(), rows, cols + 3, opts, predWide.data());
  compare(name + " predict(stride)", predWide, pred, 0, 0);

  std::printf("ok  (%zu trees, %zu nodes, %d outputs)\n", m->numTrees(), m->nodes.size(), m->numGroups);
}

static void expectThrow(const char* what, const std::string& data, const std::string& hint = "") {
  bool threw = false;
  try {
    loadModel(reinterpret_cast<const uint8_t*>(data.data()), data.size(), hint);
  } catch (const std::exception&) {
    threw = true;
  }
  CHECK(threw, "expected load of %s to throw", what);
}

static void errorCases(const std::string& dir) {
  std::printf("%-28s ", "error handling");
  expectThrow("empty", "");
  expectThrow("garbage", "hello world");
  expectThrow("bad json", "{\"learner\": ");
  expectThrow("json without learner", "{\"a\": 1}");
  expectThrow("bad lightgbm", "tree\nversion=v4\nnum_class=1\n");
  const std::string xgb = readFile(dir + "/xgb_binary.json");
  expectThrow("truncated xgboost json", xgb.substr(0, xgb.size() / 2));
  const std::string ubj = readFile(dir + "/xgb_binary_ubj.ubj");
  expectThrow("truncated xgboost ubj", ubj.substr(0, ubj.size() / 2));
  const std::string lgb = readFile(dir + "/lgb_binary.txt");
  {
    // Corrupt a child index so it points backwards: must be rejected, not loop.
    std::string bad = lgb;
    size_t p = bad.find("left_child=");
    bad.replace(p, 11, "left_child=0 ");
    expectThrow("cyclic lightgbm tree", bad);
  }
  {
    // Header counts must be valid integers, and the number of outputs must be backed by trees:
    // a few bytes claiming billions of classes used to allocate gigabytes at load.
    auto replaced = [](std::string s, const std::string& from, const std::string& to) {
      const size_t p = s.find(from);
      CHECK(p != std::string::npos, "fixture is missing '%s'", from.c_str());
      if (p != std::string::npos) s.replace(p, from.size(), to);
      return s;
    };
    expectThrow("lightgbm with 2e9 classes and no trees",
                "tree\nversion=v4\nnum_class=2000000000\nnum_tree_per_iteration=2000000000\nmax_feature_idx=0\n"
                "end of trees\n");
    expectThrow("lightgbm num_class past int32",
                replaced(lgb, "num_class=1\nnum_tree_per_iteration=1\n",
                         "num_class=99999999999\nnum_tree_per_iteration=99999999999\n"));
    expectThrow("lightgbm max_feature_idx at int32 max", replaced(lgb, "max_feature_idx=5", "max_feature_idx=2147483647"));
    expectThrow("lightgbm non-numeric max_feature_idx", replaced(lgb, "max_feature_idx=5", "max_feature_idx=five"));
    expectThrow("xgboost with 2e9 classes", replaced(xgb, "\"num_class\":\"0\"", "\"num_class\":\"2000000000\""));
    expectThrow("xgboost num_feature 1e30", replaced(xgb, "\"num_class\":\"0\",\"num_feature\":\"6\"",
                                                    "\"num_class\":\"0\",\"num_feature\":\"1e30\""));
    expectThrow("xgboost negative num_class", replaced(xgb, "\"num_class\":\"0\"", "\"num_class\":\"-3\""));
  }
  {
    // CRLF line endings must load.
    std::string crlf;
    for (char ch : lgb) {
      if (ch == '\n') crlf += '\r';
      crlf += ch;
    }
    bool ok = true;
    try {
      loadModel(reinterpret_cast<const uint8_t*>(crlf.data()), crlf.size());
    } catch (const std::exception& e) {
      ok = false;
      std::fprintf(stderr, "  crlf: %s\n", e.what());
    }
    CHECK(ok, "CRLF LightGBM model should load");
  }
  std::printf("ok\n");
}

static void benchmark(const std::string& dir) {
  auto m = loadModelFromFile(dir + "/xgb_multi_softprob.json");
  const size_t rows = 20000;
  std::vector<double> x(rows * static_cast<size_t>(m->numFeatures));
  for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(static_cast<double>(i) * 0.37) * 2;
  std::vector<double> out(rows * static_cast<size_t>(m->numGroups));
  PredictOptions o;
  auto t0 = std::chrono::steady_clock::now();
  m->predict(x.data(), rows, static_cast<size_t>(m->numFeatures), o, out.data());
  auto t1 = std::chrono::steady_clock::now();
  double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  std::printf("benchmark: %zu rows x %zu trees in %.2f ms (%.3f us/row)\n", rows, m->numTrees(), us / 1000, us / rows);
}

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : "test/fixtures";
  DIR* d = opendir(dir.c_str());
  if (!d) {
    std::fprintf(stderr, "cannot open fixtures dir %s\n", dir.c_str());
    return 2;
  }
  std::vector<std::string> files;
  while (dirent* e = readdir(d)) {
    std::string f = e->d_name;
    if (f.size() > 14 && f.compare(f.size() - 14, 14, ".expected.json") == 0) files.push_back(f);
  }
  closedir(d);
  std::sort(files.begin(), files.end());
  for (const auto& f : files) {
    try {
      runCase(dir, f);
    } catch (const std::exception& e) {
      CHECK(false, "%s threw: %s", f.c_str(), e.what());
      std::printf("threw\n");
    }
  }
  errorCases(dir);
  benchmark(dir);
  std::printf("\n%d checks, %d failures across %zu fixtures\n", g_checks, g_failures, files.size());
  return g_failures == 0 ? 0 : 1;
}

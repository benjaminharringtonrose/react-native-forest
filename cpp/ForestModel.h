// Compiled, framework-independent representation of a tree ensemble and the
// prediction routines that run on it. XGBoost and LightGBM models are both
// lowered into this form by the loaders in ModelLoader.cpp.
#pragma once

#include <cstddef>
#include <climits>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace forest {

enum class ModelFormat : uint8_t { XGBoost, LightGBM };

// How raw scores (margins) are turned into predictions.
enum class Transform : uint8_t {
  Identity,
  Sigmoid,       // 1 / (1 + exp(-scale * x)), applied to every output
  Softmax,       // softmax across output groups
  ArgMax,        // index of the largest margin (XGBoost multi:softmax)
  Exp,           // exp(x): poisson, gamma, tweedie, cox, aft
  Hinge,         // x > 0 ? 1 : 0 (XGBoost binary:hinge)
  SignedSquare,  // sign(x) * x^2 (LightGBM reg_sqrt)
  Log1pExp,      // log(1 + exp(x)) (LightGBM cross_entropy_lambda)
  Sort,          // ascending across outputs (XGBoost reg:quantileerror: quantiles never cross)
};

namespace node_flags {
constexpr uint8_t kDefaultLeft = 1 << 0;   // missing values go left
constexpr uint8_t kCategorical = 1 << 1;   // categorical split
constexpr uint8_t kMissingNaN = 1 << 2;    // NaN is "missing" (else NaN is treated as 0)
constexpr uint8_t kMissingZero = 1 << 3;   // |x| <= 1e-35 is "missing" (LightGBM zero_as_missing)
constexpr uint8_t kCatInSetLeft = 1 << 4;  // categories in the bitset go left (LightGBM); else right (XGBoost)
constexpr uint8_t kLeaf = 1 << 5;
}  // namespace node_flags

// Trees are stored in depth-first pre-order. Leaves point to themselves
// (left == right == own index), so stepping from a leaf is a no-op: this lets
// several rows walk a tree in lockstep for a fixed number of steps without
// checking for leaves.
struct Node {
  double value = 0;       // split threshold for internal nodes, output for leaves
  int32_t feature = 0;    // split feature (0 for leaves; read but irrelevant)
  int32_t left = -1;      // absolute node index
  int32_t right = -1;     // absolute node index
  int32_t leafId = -1;    // leaves: id reported by the reference library
  uint32_t catBegin = 0;  // first word of this node's category bitset in Model::catBits
  uint16_t catWords = 0;  // number of 32-bit words in the bitset
  uint8_t flags = 0;

  bool isLeaf() const { return (flags & node_flags::kLeaf) != 0; }
};

// Shallow trees are additionally compiled into a complete binary tree
// ("heap") layout: node i has children 2i+1 and 2i+2, so the next node is
// computed rather than loaded. Leaves above the bottom level are replicated
// down, so every row takes exactly `depth` steps with no data-dependent
// branches. XGBoost's CPU predictor uses the same idea.
struct DenseNode {
  double value = 0;  // threshold
  int32_t feature = 0;
  uint8_t flags = 0;  // node_flags of the original split (0 for padding)
  uint8_t pad_[3] = {0, 0, 0};
};

// Compact dense node for models that compare features as float32 (XGBoost):
// 8 bytes instead of 16, so twice as many trees stay in cache. The top bit of
// `feature` marks splits that need the slow path (categorical, zero as
// missing); the low 31 bits are the feature index.
struct DenseNodeF32 {
  static constexpr int32_t kSlowBit = INT32_MIN;
  float value = 0;  // threshold, exactly as XGBoost stores it
  int32_t feature = 0;
};

struct PredictOptions {
  bool rawScore = false;       // return margins instead of transformed predictions
  int32_t iterationBegin = 0;  // first boosting iteration to use
  int32_t iterationEnd = 0;    // one past the last iteration; <= 0 means "all"
  int32_t numThreads = 1;      // <= 0 means "pick automatically"
};

class Model {
 public:
  ModelFormat format = ModelFormat::XGBoost;
  std::string objective;
  std::vector<std::string> featureNames;
  int32_t numFeatures = 0;
  int32_t numGroups = 1;           // number of raw outputs per row (classes for multiclass)
  int32_t treesPerIteration = 1;   // trees grown per boosting round
  std::vector<double> baseMargin;  // per group, added to the sum of leaves
  Transform transform = Transform::Identity;
  double sigmoidScale = 1.0;
  bool averageOutput = false;    // LightGBM random forest mode
  bool lessOrEqual = false;      // LightGBM splits on x <= t, XGBoost on x < t
  bool float32Features = false;  // XGBoost compares features as float32

  std::vector<Node> nodes;
  std::vector<int32_t> treeRoots;   // index into nodes for each tree
  std::vector<int32_t> treeDepths;  // longest root-to-leaf path (edges) per tree
  std::vector<int32_t> treeGroups;  // output group for each tree
  std::vector<double> treeWeights;  // per-tree scale (DART); empty = all 1
  std::vector<uint32_t> catBits;

  // Dense layout (see DenseNode); built by compile() for shallow trees.
  // treeDenseBase[t] < 0 means tree t uses `nodes` only. Depth 8 keeps a
  // dense tree within ~6 KB.
  static constexpr int32_t kDefaultMaxDenseDepth = 8;
  std::vector<DenseNode> denseNodes;        // when !float32Features
  std::vector<DenseNodeF32> denseNodes32;  // when float32Features
  std::vector<int32_t> denseRef;  // index of the original node in `nodes`, -1 for padding
  std::vector<double> denseLeafValues;
  std::vector<int32_t> denseLeafIds;
  std::vector<int32_t> treeDenseBase;      // offset into denseNodes / denseRef
  std::vector<int32_t> treeDenseLeafBase;  // offset into denseLeafValues / denseLeafIds

  size_t numTrees() const { return treeRoots.size(); }
  int32_t numIterations() const {
    return treesPerIteration > 0 ? static_cast<int32_t>(numTrees() / static_cast<size_t>(treesPerIteration)) : 0;
  }

  // Number of values produced per row by predict().
  int32_t outputsPerRow(const PredictOptions& opts) const;

  // Predicts `rows` rows read from `data` (row-major, `stride` elements between
  // rows; stride must be >= numFeatures). Writes rows * outputsPerRow(opts)
  // doubles to `out`. NaN marks a missing value.
  void predict(const double* data, size_t rows, size_t stride, const PredictOptions& opts, double* out) const;
  void predict(const float* data, size_t rows, size_t stride, const PredictOptions& opts, double* out) const;

  // Writes the leaf reached in each tree: rows * (number of trees used) values.
  // Leaf ids match the reference library (XGBoost node id, LightGBM leaf index).
  size_t leafCount(const PredictOptions& opts) const;
  void predictLeaf(const double* data, size_t rows, size_t stride, const PredictOptions& opts, double* out) const;
  void predictLeaf(const float* data, size_t rows, size_t stride, const PredictOptions& opts, double* out) const;

  // Checks internal consistency (child indices, features, bitsets). Throws.
  void validate() const;

  // Builds the dense layout for trees no deeper than maxDenseDepth. Call
  // after validate(). Deeper trees are walked through `nodes`.
  void compile(int32_t maxDenseDepth = kDefaultMaxDenseDepth);

  // Approximate heap footprint, in bytes.
  size_t memoryUsage() const;

 private:
  void resolveTreeRange(const PredictOptions& opts, size_t& begin, size_t& end) const;
  template <bool kLessOrEqual, bool kFloat32, typename T>
  void accumulateBlock(const T* rows, size_t n, size_t stride, size_t tBegin, size_t tEnd, double* margins) const;
  template <bool kLessOrEqual, bool kFloat32, typename T>
  void accumulateRowAcrossTrees(const T* row, size_t tBegin, size_t tEnd, double* margin) const;
  template <bool kLessOrEqual, bool kFloat32, typename T>
  void leafBlock(const T* rows, size_t n, size_t stride, size_t tBegin, size_t tEnd, double* out) const;
  template <bool kFloat32>
  const auto* denseData() const {
    if constexpr (kFloat32)
      return denseNodes32.data();
    else
      return denseNodes.data();
  }
  template <typename T>
  void predictImpl(const T* data, size_t rows, size_t stride, const PredictOptions& opts, double* out) const;
  void applyTransform(const double* margin, bool raw, double* out) const;
  template <typename T>
  void predictLeafImpl(const T* data, size_t rows, size_t stride, const PredictOptions& opts, double* out) const;
};

// Detects the format and builds a model from a serialized XGBoost (JSON or
// UBJSON) or LightGBM (text) model. `formatHint` may be "", "xgboost",
// "lightgbm", "json", "ubj" or "txt". Throws std::runtime_error.
std::shared_ptr<Model> loadModel(const uint8_t* data, size_t size, const std::string& formatHint = "");
std::shared_ptr<Model> loadModelFromFile(const std::string& path, const std::string& formatHint = "");

const char* formatName(ModelFormat f);

}  // namespace forest

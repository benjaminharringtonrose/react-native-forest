#include "ForestModel.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>

#if defined(__GNUC__) || defined(__clang__)
#define FOREST_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define FOREST_NOINLINE __attribute__((noinline))
#else
#define FOREST_UNLIKELY(x) (x)
#define FOREST_NOINLINE
#endif

namespace forest {

const char* formatName(ModelFormat f) {
  return f == ModelFormat::XGBoost ? "xgboost" : "lightgbm";
}

namespace {

// Rows per block: every tree is walked by a whole block before moving on, so
// the tree stays in cache (the same strategy as XGBoost's CPU predictor).
constexpr size_t kRowBlock = 64;
// Rows walked in lockstep through one tree. Their paths are independent, so
// the CPU overlaps them instead of stalling on one dependent chain of loads
// and mispredicted branches.
constexpr size_t kLanes = 8;
// Batches smaller than this interleave trees instead of rows.
constexpr size_t kSmallBatch = 4;
constexpr double kZeroThreshold = 1e-35;

// Feature value as the reference library sees it: XGBoost compares float32.
template <typename T>
inline double featureValue(const T* row, int32_t feature, bool float32) {
  double x = static_cast<double>(row[feature]);
  return float32 ? static_cast<double>(static_cast<float>(x)) : x;
}

inline bool bitsetContains(const uint32_t* bits, uint32_t words, double x) {
  // Callers guarantee x >= 0 and finite.
  if (x >= 4294967296.0) return false;
  uint32_t pos = static_cast<uint32_t>(x);
  uint32_t word = pos >> 5;
  if (word >= words) return false;
  return (bits[word] >> (pos & 31)) & 1u;
}

// Missing values, zero-as-missing and categorical splits: rare, kept out of
// line so the common numeric step stays small and branch-free.
template <bool kLessOrEqual>
FOREST_NOINLINE int32_t slowStep(const Node& n, double x, const uint32_t* catBits) {
  using namespace node_flags;
  const bool defaultLeft = (n.flags & kDefaultLeft) != 0;

  if (n.flags & kCategorical) {
    const bool inSetGoesLeft = (n.flags & kCatInSetLeft) != 0;
    if (std::isnan(x)) {
      if (inSetGoesLeft) return n.right;      // LightGBM: NaN goes right
      return defaultLeft ? n.left : n.right;  // XGBoost: NaN is missing
    }
    if (x < 0 || std::isinf(x)) {
      // LightGBM sends negative categories right; XGBoost treats invalid
      // categories as "not in set", which goes left.
      return inSetGoesLeft ? n.right : n.left;
    }
    const bool in = bitsetContains(catBits + n.catBegin, n.catWords, x);
    return (in == inSetGoesLeft) ? n.left : n.right;
  }

  if (std::isnan(x)) {
    if (n.flags & kMissingNaN) return defaultLeft ? n.left : n.right;
    x = 0.0;
  }
  if ((n.flags & kMissingZero) && x >= -kZeroThreshold && x <= kZeroThreshold) {
    return defaultLeft ? n.left : n.right;
  }
  if (kLessOrEqual) return x <= n.value ? n.left : n.right;
  return x < n.value ? n.left : n.right;
}

// One step down the tree. A leaf steps to itself.
template <bool kLessOrEqual, bool kFloat32, typename T>
inline int32_t step(const Node& n, const T* row, const uint32_t* catBits) {
  constexpr uint8_t kSlow = node_flags::kCategorical | node_flags::kMissingZero;
  const double x = featureValue(row, n.feature, kFloat32);
  if (FOREST_UNLIKELY((n.flags & kSlow) != 0 || std::isnan(x))) return slowStep<kLessOrEqual>(n, x, catBits);
  const bool goLeft = kLessOrEqual ? (x <= n.value) : (x < n.value);
  // Select without a branch: the direction is data dependent and
  // mispredicts about half the time.
  const int32_t mask = -static_cast<int32_t>(goLeft);
  return n.right ^ ((n.left ^ n.right) & mask);
}

template <bool kLessOrEqual, bool kFloat32, typename T>
inline const Node& findLeaf(const Node* nodes, int32_t root, const T* row, const uint32_t* catBits) {
  const Node* n = nodes + root;
  while (!n->isLeaf()) n = nodes + step<kLessOrEqual, kFloat32>(*n, row, catBits);
  return *n;
}

// Direction (0 = left, 1 = right) at a dense node whose split needs the slow
// path. Padding nodes (ref < 0) lead to identical subtrees, so any direction
// is correct.
template <bool kLessOrEqual>
FOREST_NOINLINE int32_t denseSlowDirection(const Node* nodes, int32_t ref, double x, const uint32_t* catBits) {
  if (ref < 0) return 0;
  const Node& n = nodes[ref];
  return slowStep<kLessOrEqual>(n, x, catBits) == n.left ? 0 : 1;
}

constexpr uint8_t kSlowFlags = node_flags::kCategorical | node_flags::kMissingZero;

// Direction (0 = left, 1 = right) at dense node `n` for one row. `ref` points
// at the original node index and is only read on the slow path.
template <bool kLessOrEqual, bool kFloat32, typename T>
inline int32_t denseDirection(const DenseNode& n, const int32_t* ref, const T* row, const Node* nodes,
                              const uint32_t* catBits) {
  const double x = featureValue(row, n.feature, kFloat32);
  if (FOREST_UNLIKELY((n.flags & kSlowFlags) != 0 || std::isnan(x)))
    return denseSlowDirection<kLessOrEqual>(nodes, *ref, x, catBits);
  return kLessOrEqual ? !(x <= n.value) : !(x < n.value);
}

// Compact node: compares in float32, exactly as XGBoost does (thresholds are
// float32 in the model file, so nothing is lost).
template <bool kLessOrEqual, bool kFloat32, typename T>
inline int32_t denseDirection(const DenseNodeF32& n, const int32_t* ref, const T* row, const Node* nodes,
                              const uint32_t* catBits) {
  const float x = static_cast<float>(row[n.feature & INT32_MAX]);
  if (FOREST_UNLIKELY(n.feature < 0 || std::isnan(x)))
    return denseSlowDirection<kLessOrEqual>(nodes, *ref, static_cast<double>(x), catBits);
  return kLessOrEqual ? !(x <= n.value) : !(x < n.value);
}

// Walks up to kLanes rows through a dense tree in lockstep. Paths are
// independent, so the CPU overlaps them. Returns leaf slots in `slot`.
template <bool kLessOrEqual, bool kFloat32, typename T, typename DenseT>
inline void walkDense(const DenseT* tree, const int32_t* refs, const Node* nodes, int32_t depth, const T* rows,
                      size_t stride, size_t lanes, const uint32_t* catBits, int32_t* slot) {
  for (size_t j = 0; j < lanes; ++j) slot[j] = 0;
  auto stepLane = [&](size_t j) {
    const int32_t i = slot[j];
    slot[j] = 2 * i + 1 +
              denseDirection<kLessOrEqual, kFloat32>(tree[i], refs + i, rows + j * stride, nodes, catBits);
  };
  for (int32_t d = 0; d < depth; ++d) {
    if (lanes == kLanes) {
      for (size_t j = 0; j < kLanes; ++j) stepLane(j);
    } else {
      for (size_t j = 0; j < lanes; ++j) stepLane(j);
    }
  }
  const int32_t firstLeaf = (1 << depth) - 1;
  for (size_t j = 0; j < lanes; ++j) slot[j] -= firstLeaf;
}

inline double sigmoid(double x) {
  return 1.0 / (1.0 + std::exp(-x));
}

// Runs fn(rowBegin, rowEnd) over [0, rows) on up to `threads` threads.
template <typename Fn>
void parallelRows(size_t rows, int32_t threads, size_t workPerRow, Fn&& fn) {
  size_t n = 1;
  if (threads <= 0) {
    // Automatic: only parallelize when there is enough work (~2M node
    // visits per thread) to amortize starting threads.
    size_t hw = std::max(1u, std::thread::hardware_concurrency());
    size_t work = rows * std::max<size_t>(workPerRow, 1);
    n = std::min<size_t>(hw, std::max<size_t>(1, work / (1u << 21)));
    n = std::min<size_t>(n, 8);
  } else {
    n = static_cast<size_t>(threads);
  }
  n = std::min(n, rows);
  if (n <= 1) {
    fn(size_t{0}, rows);
    return;
  }
  // Keep chunk boundaries on block multiples so results do not depend on
  // the thread count.
  size_t chunk = (rows + n - 1) / n;
  chunk = (chunk + kRowBlock - 1) / kRowBlock * kRowBlock;
  std::vector<std::thread> pool;
  pool.reserve(n - 1);
  for (size_t b = chunk; b < rows; b += chunk) {
    size_t e = std::min(rows, b + chunk);
    pool.emplace_back([&fn, b, e] { fn(b, e); });
  }
  fn(size_t{0}, std::min(rows, chunk));
  for (auto& th : pool) th.join();
}

// XGBoost compares features as float32. Converting a block of float64 rows
// once is cheaper than converting at every node visit when the model visits
// many more nodes per row than it has features.
inline bool convertRowsToFloat(bool float32Features, int32_t numFeatures, size_t trees) {
  return float32Features && static_cast<size_t>(numFeatures) <= 4 * trees;
}

template <typename T>
const float* toFloatBlock(const T* rows, size_t n, size_t stride, size_t numFeatures, std::vector<float>& buf) {
  buf.resize(n * numFeatures);
  for (size_t r = 0; r < n; ++r) {
    const T* src = rows + r * stride;
    float* dst = buf.data() + r * numFeatures;
    for (size_t f = 0; f < numFeatures; ++f) dst[f] = static_cast<float>(src[f]);
  }
  return buf.data();
}

}  // namespace

int32_t Model::outputsPerRow(const PredictOptions& opts) const {
  if (!opts.rawScore && transform == Transform::ArgMax) return 1;
  return numGroups;
}

void Model::resolveTreeRange(const PredictOptions& opts, size_t& begin, size_t& end) const {
  const int32_t iters = numIterations();
  int32_t b = std::max(0, opts.iterationBegin);
  int32_t e = opts.iterationEnd <= 0 ? iters : std::min(opts.iterationEnd, iters);
  if (b > e) b = e;
  begin = static_cast<size_t>(b) * static_cast<size_t>(treesPerIteration);
  end = static_cast<size_t>(e) * static_cast<size_t>(treesPerIteration);
  // Trees left over from an incomplete final round (should not happen with
  // well-formed models) are only included when predicting "all".
  if (opts.iterationEnd <= 0) end = numTrees();
}

size_t Model::leafCount(const PredictOptions& opts) const {
  size_t b, e;
  resolveTreeRange(opts, b, e);
  return e - b;
}

template <bool kLessOrEqual, bool kFloat32, typename T>
void Model::accumulateBlock(const T* rows, size_t n, size_t stride, size_t tBegin, size_t tEnd, double* margins) const {
  const Node* nodesPtr = nodes.data();
  const uint32_t* cats = catBits.data();
  const size_t groups = static_cast<size_t>(numGroups);
  const bool weighted = !treeWeights.empty();
  int32_t slot[kLanes];
  if (n < kSmallBatch) {
    // Few rows: there is not enough independent work across rows, so walk
    // kLanes trees at once for each row instead.
    for (size_t r = 0; r < n; ++r)
      accumulateRowAcrossTrees<kLessOrEqual, kFloat32>(rows + r * stride, tBegin, tEnd, margins + r * groups);
    return;
  }
  for (size_t t = tBegin; t < tEnd; ++t) {
    const size_t g = static_cast<size_t>(treeGroups[t]);
    const double w = weighted ? treeWeights[t] : 1.0;
    const int32_t denseBase = treeDenseBase[t];
    if (denseBase >= 0) {
      const auto* tree = denseData<kFloat32>() + denseBase;
      const int32_t* refs = denseRef.data() + denseBase;
      const double* leafValues = denseLeafValues.data() + treeDenseLeafBase[t];
      const int32_t depth = treeDepths[t];
      for (size_t r0 = 0; r0 < n; r0 += kLanes) {
        const size_t lanes = std::min(kLanes, n - r0);
        walkDense<kLessOrEqual, kFloat32>(tree, refs, nodesPtr, depth, rows + r0 * stride, stride, lanes, cats, slot);
        for (size_t j = 0; j < lanes; ++j) {
          const double v = leafValues[slot[j]];
          margins[(r0 + j) * groups + g] += weighted ? v * w : v;
        }
      }
    } else {
      // Deep (typically unbalanced, leaf-wise) trees: walk each row on its
      // own so short paths finish early.
      const int32_t root = treeRoots[t];
      for (size_t r = 0; r < n; ++r) {
        const double v = findLeaf<kLessOrEqual, kFloat32>(nodesPtr, root, rows + r * stride, cats).value;
        margins[r * groups + g] += weighted ? v * w : v;
      }
    }
  }
}

template <bool kLessOrEqual, bool kFloat32, typename T>
void Model::accumulateRowAcrossTrees(const T* row, size_t tBegin, size_t tEnd, double* margin) const {
  const Node* nodesPtr = nodes.data();
  const uint32_t* cats = catBits.data();
  const bool weighted = !treeWeights.empty();
  const auto* dense = denseData<kFloat32>();
  std::remove_pointer_t<decltype(dense)> const* tree[kLanes];
  const int32_t* refs[kLanes];
  int32_t depth[kLanes];
  int32_t slot[kLanes];
  double value[kLanes];
  int32_t ptr[kLanes];
  size_t ptrLane[kLanes];
  for (size_t t0 = tBegin; t0 < tEnd; t0 += kLanes) {
    const size_t lanes = std::min(kLanes, tEnd - t0);
    int32_t maxDepth = 0;
    size_t numPtr = 0;
    for (size_t j = 0; j < lanes; ++j) {
      const size_t t = t0 + j;
      const int32_t base = treeDenseBase[t];
      if (base >= 0) {
        tree[j] = dense + base;
        refs[j] = denseRef.data() + base;
        depth[j] = treeDepths[t];
        maxDepth = std::max(maxDepth, depth[j]);
      } else {
        tree[j] = nullptr;
        depth[j] = 0;
        ptr[numPtr] = treeRoots[t];
        ptrLane[numPtr++] = j;
      }
      slot[j] = 0;
    }
    // Deep trees: pointer walks in lockstep. Leaves step to themselves, so
    // keep going until every walk has reached one.
    if (numPtr > 0) {
      for (bool more = true; more;) {
        more = false;
        for (size_t k = 0; k < numPtr; ++k) {
          ptr[k] = step<kLessOrEqual, kFloat32>(nodesPtr[ptr[k]], row, cats);
          more |= !nodesPtr[ptr[k]].isLeaf();
        }
      }
      for (size_t k = 0; k < numPtr; ++k) value[ptrLane[k]] = nodesPtr[ptr[k]].value;
    }
    for (int32_t d = 0; d < maxDepth; ++d) {
      for (size_t j = 0; j < lanes; ++j) {
        if (d >= depth[j]) continue;
        const int32_t i = slot[j];
        slot[j] = 2 * i + 1 + denseDirection<kLessOrEqual, kFloat32>(tree[j][i], refs[j] + i, row, nodesPtr, cats);
      }
    }
    // Add in tree order so results match the row-blocked path bit for bit.
    for (size_t j = 0; j < lanes; ++j) {
      const size_t t = t0 + j;
      if (tree[j])
        value[j] = denseLeafValues[static_cast<size_t>(treeDenseLeafBase[t]) +
                                   static_cast<size_t>(slot[j] - ((1 << depth[j]) - 1))];
      margin[treeGroups[t]] += weighted ? value[j] * treeWeights[t] : value[j];
    }
  }
}

template <bool kLessOrEqual, bool kFloat32, typename T>
void Model::leafBlock(const T* rows, size_t n, size_t stride, size_t tBegin, size_t tEnd, double* out) const {
  const Node* nodesPtr = nodes.data();
  const uint32_t* cats = catBits.data();
  const size_t perRow = tEnd - tBegin;
  int32_t slot[kLanes];
  for (size_t t = tBegin; t < tEnd; ++t) {
    const size_t col = t - tBegin;
    const int32_t denseBase = treeDenseBase[t];
    if (denseBase >= 0) {
      const int32_t* leafIds = denseLeafIds.data() + treeDenseLeafBase[t];
      for (size_t r0 = 0; r0 < n; r0 += kLanes) {
        const size_t lanes = std::min(kLanes, n - r0);
        walkDense<kLessOrEqual, kFloat32>(denseData<kFloat32>() + denseBase, denseRef.data() + denseBase, nodesPtr,
                                          treeDepths[t], rows + r0 * stride, stride, lanes, cats, slot);
        for (size_t j = 0; j < lanes; ++j) out[(r0 + j) * perRow + col] = leafIds[slot[j]];
      }
    } else {
      for (size_t r = 0; r < n; ++r) {
        out[r * perRow + col] =
            findLeaf<kLessOrEqual, kFloat32>(nodesPtr, treeRoots[t], rows + r * stride, cats).leafId;
      }
    }
  }
}

void Model::compile(int32_t maxDenseDepth) {
  treeDenseBase.assign(numTrees(), -1);
  treeDenseLeafBase.assign(numTrees(), -1);
  denseNodes.clear();
  denseNodes32.clear();
  denseRef.clear();
  denseLeafValues.clear();
  denseLeafIds.clear();

  struct Item {
    int32_t node;  // index in `nodes`
    int32_t slot;  // heap slot
    int32_t depth;
  };
  std::vector<Item> stack;
  for (size_t t = 0; t < numTrees(); ++t) {
    const int32_t depth = treeDepths[t];
    if (depth > maxDenseDepth) continue;
    const size_t internal = (size_t{1} << depth) - 1;
    const size_t leaves = size_t{1} << depth;
    const size_t base = denseRef.size();
    const size_t leafBase = denseLeafValues.size();
    treeDenseBase[t] = static_cast<int32_t>(base);
    treeDenseLeafBase[t] = static_cast<int32_t>(leafBase);
    if (float32Features)
      denseNodes32.resize(base + internal);
    else
      denseNodes.resize(base + internal);
    denseRef.resize(base + internal, -1);
    denseLeafValues.resize(leafBase + leaves);
    denseLeafIds.resize(leafBase + leaves);

    stack.clear();
    stack.push_back({treeRoots[t], 0, 0});
    while (!stack.empty()) {
      const Item it = stack.back();
      stack.pop_back();
      const Node& src = nodes[static_cast<size_t>(it.node)];
      if (it.depth == depth) {
        // validate() guarantees only leaves reach the bottom level.
        denseLeafValues[leafBase + static_cast<size_t>(it.slot) - internal] = src.value;
        denseLeafIds[leafBase + static_cast<size_t>(it.slot) - internal] = src.leafId;
        continue;
      }
      const size_t at = base + static_cast<size_t>(it.slot);
      if (src.isLeaf()) {
        // Padding: both children lead to copies of this leaf.
        stack.push_back({it.node, 2 * it.slot + 1, it.depth + 1});
        stack.push_back({it.node, 2 * it.slot + 2, it.depth + 1});
        continue;
      }
      if (float32Features) {
        DenseNodeF32& dn = denseNodes32[at];
        dn.value = static_cast<float>(src.value);  // exact: loaded as float32
        dn.feature = src.feature | ((src.flags & kSlowFlags) ? DenseNodeF32::kSlowBit : 0);
      } else {
        DenseNode& dn = denseNodes[at];
        dn.value = src.value;
        dn.feature = src.feature;
        dn.flags = src.flags;
      }
      denseRef[base + static_cast<size_t>(it.slot)] = it.node;
      stack.push_back({src.left, 2 * it.slot + 1, it.depth + 1});
      stack.push_back({src.right, 2 * it.slot + 2, it.depth + 1});
    }
  }
  denseNodes.shrink_to_fit();
  denseNodes32.shrink_to_fit();
  denseRef.shrink_to_fit();
  denseLeafValues.shrink_to_fit();
  denseLeafIds.shrink_to_fit();
}

template <typename T>
void Model::predictImpl(const T* data, size_t rows, size_t stride, const PredictOptions& opts, double* out) const {
  if (stride < static_cast<size_t>(numFeatures))
    throw std::invalid_argument("row stride is smaller than the number of features");
  size_t tBegin, tEnd;
  resolveTreeRange(opts, tBegin, tEnd);
  const size_t groups = static_cast<size_t>(numGroups);
  const size_t outPerRow = static_cast<size_t>(outputsPerRow(opts));
  const size_t usedIterations = (tEnd - tBegin) / static_cast<size_t>(treesPerIteration);
  // LightGBM only averages random-forest output for transformed predictions;
  // raw scores are the plain sum (matches the reference library).
  const bool average = averageOutput && !opts.rawScore && usedIterations > 0;

  const bool convert =
      std::is_same_v<T, double> && convertRowsToFloat(float32Features, numFeatures, tEnd - tBegin);
  const size_t nf = static_cast<size_t>(numFeatures);

  auto work = [&](size_t rBegin, size_t rEnd) {
    std::vector<double> block(kRowBlock * groups);
    std::vector<float> rowsF32;
    for (size_t b0 = rBegin; b0 < rEnd; b0 += kRowBlock) {
      const size_t bn = std::min(kRowBlock, rEnd - b0);
      std::fill(block.begin(), block.begin() + static_cast<std::ptrdiff_t>(bn * groups), 0.0);
      const T* rowsPtr = data + b0 * stride;
      // XGBoost: x < t on float32 features; LightGBM: x <= t on doubles.
      if (convert) {
        const float* f = toFloatBlock(rowsPtr, bn, stride, nf, rowsF32);
        if (lessOrEqual)
          accumulateBlock<true, true>(f, bn, nf, tBegin, tEnd, block.data());
        else
          accumulateBlock<false, true>(f, bn, nf, tBegin, tEnd, block.data());
      } else if (lessOrEqual) {
        if (float32Features)
          accumulateBlock<true, true>(rowsPtr, bn, stride, tBegin, tEnd, block.data());
        else
          accumulateBlock<true, false>(rowsPtr, bn, stride, tBegin, tEnd, block.data());
      } else {
        if (float32Features)
          accumulateBlock<false, true>(rowsPtr, bn, stride, tBegin, tEnd, block.data());
        else
          accumulateBlock<false, false>(rowsPtr, bn, stride, tBegin, tEnd, block.data());
      }
      for (size_t i = 0; i < bn; ++i) {
        double* margin = block.data() + i * groups;
        for (size_t g = 0; g < groups; ++g) {
          if (average) margin[g] /= static_cast<double>(usedIterations);
          margin[g] += baseMargin[g];
        }
        applyTransform(margin, opts.rawScore, out + (b0 + i) * outPerRow);
      }
    }
  };
  parallelRows(rows, opts.numThreads, (tEnd - tBegin) * 8, work);
}

void Model::applyTransform(const double* margin, bool raw, double* o) const {
  const size_t groups = static_cast<size_t>(numGroups);
  if (raw) {
    std::copy(margin, margin + groups, o);
    return;
  }
  switch (transform) {
    case Transform::Identity:
      std::copy(margin, margin + groups, o);
      break;
    case Transform::Sigmoid:
      for (size_t g = 0; g < groups; ++g) o[g] = sigmoid(sigmoidScale * margin[g]);
      break;
    case Transform::Softmax: {
      double mx = margin[0];
      for (size_t g = 1; g < groups; ++g) mx = std::max(mx, margin[g]);
      double sum = 0;
      for (size_t g = 0; g < groups; ++g) sum += (o[g] = std::exp(margin[g] - mx));
      for (size_t g = 0; g < groups; ++g) o[g] /= sum;
      break;
    }
    case Transform::ArgMax: {
      size_t best = 0;
      for (size_t g = 1; g < groups; ++g)
        if (margin[g] > margin[best]) best = g;
      o[0] = static_cast<double>(best);
      break;
    }
    case Transform::Exp:
      for (size_t g = 0; g < groups; ++g) o[g] = std::exp(margin[g]);
      break;
    case Transform::Hinge:
      for (size_t g = 0; g < groups; ++g) o[g] = margin[g] > 0 ? 1.0 : 0.0;
      break;
    case Transform::SignedSquare:
      for (size_t g = 0; g < groups; ++g) o[g] = (margin[g] < 0 ? -1.0 : 1.0) * margin[g] * margin[g];
      break;
    case Transform::Log1pExp:
      for (size_t g = 0; g < groups; ++g) {
        const double x = margin[g];
        o[g] = x > 0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x));
      }
      break;
    case Transform::Sort:
      std::copy(margin, margin + groups, o);
      std::sort(o, o + groups);
      break;
  }
}

template <typename T>
void Model::predictLeafImpl(const T* data, size_t rows, size_t stride, const PredictOptions& opts, double* out) const {
  if (stride < static_cast<size_t>(numFeatures))
    throw std::invalid_argument("row stride is smaller than the number of features");
  size_t tBegin, tEnd;
  resolveTreeRange(opts, tBegin, tEnd);
  const size_t perRow = tEnd - tBegin;
  const bool convert = std::is_same_v<T, double> && convertRowsToFloat(float32Features, numFeatures, perRow);
  const size_t nf = static_cast<size_t>(numFeatures);
  auto work = [&](size_t rBegin, size_t rEnd) {
    std::vector<float> rowsF32;
    for (size_t b0 = rBegin; b0 < rEnd; b0 += kRowBlock) {
      const size_t bn = std::min(kRowBlock, rEnd - b0);
      const T* rowsPtr = data + b0 * stride;
      double* o = out + b0 * perRow;
      if (convert) {
        const float* f = toFloatBlock(rowsPtr, bn, stride, nf, rowsF32);
        if (lessOrEqual)
          leafBlock<true, true>(f, bn, nf, tBegin, tEnd, o);
        else
          leafBlock<false, true>(f, bn, nf, tBegin, tEnd, o);
      } else if (lessOrEqual) {
        if (float32Features)
          leafBlock<true, true>(rowsPtr, bn, stride, tBegin, tEnd, o);
        else
          leafBlock<true, false>(rowsPtr, bn, stride, tBegin, tEnd, o);
      } else {
        if (float32Features)
          leafBlock<false, true>(rowsPtr, bn, stride, tBegin, tEnd, o);
        else
          leafBlock<false, false>(rowsPtr, bn, stride, tBegin, tEnd, o);
      }
    }
  };
  parallelRows(rows, opts.numThreads, perRow * 8, work);
}

void Model::predict(const double* data, size_t rows, size_t stride, const PredictOptions& opts, double* out) const {
  predictImpl(data, rows, stride, opts, out);
}
void Model::predict(const float* data, size_t rows, size_t stride, const PredictOptions& opts, double* out) const {
  predictImpl(data, rows, stride, opts, out);
}
void Model::predictLeaf(const double* data, size_t rows, size_t stride, const PredictOptions& opts, double* out) const {
  predictLeafImpl(data, rows, stride, opts, out);
}
void Model::predictLeaf(const float* data, size_t rows, size_t stride, const PredictOptions& opts, double* out) const {
  predictLeafImpl(data, rows, stride, opts, out);
}

void Model::validate() const {
  if (numGroups < 1) throw std::runtime_error("model has no outputs");
  if (static_cast<int32_t>(baseMargin.size()) != numGroups) throw std::runtime_error("base margin size mismatch");
  if (treesPerIteration < 1) throw std::runtime_error("invalid trees per iteration");
  if (treeGroups.size() != treeRoots.size() || treeDepths.size() != treeRoots.size()) {
    throw std::runtime_error("tree metadata size mismatch");
  }
  if (!treeWeights.empty() && treeWeights.size() != treeRoots.size())
    throw std::runtime_error("tree weight size mismatch");
  const int32_t nNodes = static_cast<int32_t>(nodes.size());
  for (size_t t = 0; t < treeRoots.size(); ++t) {
    if (treeRoots[t] < 0 || treeRoots[t] >= nNodes) throw std::runtime_error("tree root out of range");
    if (treeGroups[t] < 0 || treeGroups[t] >= numGroups) throw std::runtime_error("tree group out of range");
    if (t > 0 && treeRoots[t] <= treeRoots[t - 1]) throw std::runtime_error("trees out of order");
  }
  // Every child must point forward within the same tree (leaves to
  // themselves), so traversal always terminates, and every feature index
  // must be in range, so traversal never reads outside a row.
  std::vector<int32_t> depth;
  for (size_t t = 0; t < treeRoots.size(); ++t) {
    const int32_t begin = treeRoots[t];
    const int32_t end = t + 1 < treeRoots.size() ? treeRoots[t + 1] : nNodes;
    if (end - begin > 1 && numFeatures < 1) throw std::runtime_error("model with splits but no features");
    // Lockstep traversal walks exactly treeDepths[t] steps; it must cover the
    // longest path. Children follow parents, so one forward pass suffices.
    depth.assign(static_cast<size_t>(end - begin), -1);
    depth[0] = 0;
    int32_t maxDepth = 0;
    for (int32_t i = begin; i < end; ++i) {
      const Node& n = nodes[static_cast<size_t>(i)];
      if (n.isLeaf()) {
        if (n.left != i || n.right != i) throw std::runtime_error("malformed leaf");
        if (n.feature != 0) throw std::runtime_error("malformed leaf");
        continue;
      }
      if (n.feature < 0 || n.feature >= numFeatures) throw std::runtime_error("split feature out of range");
      if (n.left <= i || n.left >= end || n.right <= i || n.right >= end) {
        throw std::runtime_error("tree " + std::to_string(t) + " has an invalid child index");
      }
      const int32_t d = depth[static_cast<size_t>(i - begin)];
      if (d < 0) throw std::runtime_error("tree " + std::to_string(t) + " has an unreachable node");
      for (int32_t c : {n.left, n.right}) {
        int32_t& cd = depth[static_cast<size_t>(c - begin)];
        cd = std::max(cd, d + 1);
        maxDepth = std::max(maxDepth, d + 1);
      }
      if ((n.flags & node_flags::kCategorical) && static_cast<size_t>(n.catBegin) + n.catWords > catBits.size()) {
        throw std::runtime_error("category bitset out of range");
      }
    }
    if (treeDepths[t] != maxDepth) throw std::runtime_error("tree " + std::to_string(t) + " has an incorrect depth");
  }
}

size_t Model::memoryUsage() const {
  size_t s = sizeof(Model);
  s += nodes.capacity() * sizeof(Node);
  s += (treeRoots.capacity() + treeDepths.capacity() + treeGroups.capacity()) * sizeof(int32_t);
  s += treeWeights.capacity() * sizeof(double) + baseMargin.capacity() * sizeof(double);
  s += catBits.capacity() * sizeof(uint32_t);
  s += denseNodes.capacity() * sizeof(DenseNode) + denseNodes32.capacity() * sizeof(DenseNodeF32);
  s += denseRef.capacity() * sizeof(int32_t);
  s += denseLeafValues.capacity() * sizeof(double) + denseLeafIds.capacity() * sizeof(int32_t);
  s += (treeDenseBase.capacity() + treeDenseLeafBase.capacity()) * sizeof(int32_t);
  for (const auto& f : featureNames) s += f.capacity() + sizeof(std::string);
  return s;
}

}  // namespace forest

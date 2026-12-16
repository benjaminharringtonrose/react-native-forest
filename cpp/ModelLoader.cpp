// Loaders that lower XGBoost and LightGBM models into forest::Model.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "ForestModel.h"
#include "JsonValue.h"

namespace forest {
namespace {

[[noreturn]] void fail(const std::string& msg) {
  throw std::runtime_error(msg);
}

// Counts read from a model file. Casting an out-of-range or non-integral double to an integer is
// undefined behavior, and so is std::atoi on overflow, so header counts go through these instead.
int32_t toCount(double v, const char* what, int32_t lowest = 0) {
  if (!(v >= lowest && v <= std::numeric_limits<int32_t>::max()) || v != std::floor(v)) {
    fail(std::string("invalid ") + what + " in model");
  }
  return static_cast<int32_t>(v);
}

int32_t parseCount(const std::string& s, const char* what, int32_t lowest = 0) {
  const char* p = s.c_str();
  char* end = nullptr;
  const double v = std::strtod(p, &end);
  if (end == p) fail(std::string("invalid ") + what + " in model");
  while (*end == ' ' || *end == '\t') ++end;
  if (*end) fail(std::string("invalid ") + what + " in model");
  return toCount(v, what, lowest);
}

// The number of outputs sizes allocations at load (base margins), so it must be backed by the file's
// contents: each output needs a tree or its own base_score entry. Otherwise a few bytes claiming
// billions of classes would allocate gigabytes before any tree is read.
void checkOutputsBacked(int64_t numGroups, size_t numTrees, size_t baseEntries) {
  if (numGroups > 1 && static_cast<uint64_t>(numGroups) > std::max(numTrees, baseEntries)) {
    fail("model declares " + std::to_string(numGroups) + " outputs but has only " + std::to_string(numTrees) +
         " trees");
  }
}

// A tree in the reference library's own indexing, before lowering.
struct SourceNode {
  bool leaf = false;
  int32_t feature = -1;
  double value = 0;   // threshold or leaf value
  int32_t left = -1;  // source ids (meaning depends on the loader)
  int32_t right = -1;
  int32_t leafId = 0;  // id reported by predictLeaf
  uint8_t flags = 0;
  std::vector<uint32_t> bits;  // category bitset
};

// Appends a tree to the model in depth-first pre-order, which guarantees that
// children always follow their parent (validate() relies on it) and keeps the
// hot path of each tree contiguous in memory.
// `resolve(childRef)` maps a child reference to an index in `src`.
template <typename Resolve>
void appendTree(Model& m, const std::vector<SourceNode>& src, int32_t rootIdx, Resolve&& resolve) {
  const int32_t base = static_cast<int32_t>(m.nodes.size());
  m.treeRoots.push_back(base);
  // Stack entries: (source index, output slot to patch, isLeftChild, depth)
  struct Item {
    int32_t srcIdx;
    int32_t parentOut;
    bool isLeft;
    int32_t depth;
  };
  std::vector<Item> stack{{rootIdx, -1, false, 0}};
  size_t emitted = 0;
  int32_t maxDepth = 0;
  while (!stack.empty()) {
    Item it = stack.back();
    stack.pop_back();
    if (it.srcIdx < 0 || static_cast<size_t>(it.srcIdx) >= src.size())
      fail("tree references a node that does not exist");
    if (++emitted > src.size()) fail("tree contains a cycle");
    const SourceNode& s = src[static_cast<size_t>(it.srcIdx)];
    const int32_t outIdx = static_cast<int32_t>(m.nodes.size());
    if (it.parentOut >= 0) {
      if (it.isLeft)
        m.nodes[static_cast<size_t>(it.parentOut)].left = outIdx;
      else
        m.nodes[static_cast<size_t>(it.parentOut)].right = outIdx;
    }
    maxDepth = std::max(maxDepth, it.depth);
    Node n;
    n.value = s.value;
    if (s.leaf) {
      // Leaves step to themselves (see Node in ForestModel.h).
      n.flags = node_flags::kLeaf;
      n.feature = 0;
      n.left = outIdx;
      n.right = outIdx;
      n.leafId = s.leafId;
    } else {
      if (s.feature < 0) fail("split on a negative feature index");
      n.flags = s.flags;
      n.feature = s.feature;
      if (s.flags & node_flags::kCategorical) {
        if (s.bits.size() > std::numeric_limits<uint16_t>::max()) fail("category bitset too large");
        n.catBegin = static_cast<uint32_t>(m.catBits.size());
        n.catWords = static_cast<uint16_t>(s.bits.size());
        m.catBits.insert(m.catBits.end(), s.bits.begin(), s.bits.end());
      }
    }
    m.nodes.push_back(n);
    if (!s.leaf) {
      // Push right first so the left subtree is emitted immediately after.
      stack.push_back({resolve(s.right), outIdx, false, it.depth + 1});
      stack.push_back({resolve(s.left), outIdx, true, it.depth + 1});
    }
  }
  m.treeDepths.push_back(maxDepth);
}

std::vector<uint32_t> bitsetFromCategories(const std::vector<double>& cats) {
  std::vector<uint32_t> bits;
  for (double c : cats) {
    if (!(c >= 0) || c >= 1 << 24) fail("invalid category value in model");
    uint32_t v = static_cast<uint32_t>(c);
    size_t word = v >> 5;
    if (word >= bits.size()) bits.resize(word + 1, 0);
    bits[word] |= 1u << (v & 31);
  }
  return bits;
}

// ---------------------------------------------------------------------------
// XGBoost
// ---------------------------------------------------------------------------

std::vector<double> parseBaseScore(const Value& v) {
  // "5E-1" (XGBoost < 3), "[5E-1]" or "[a,b,c]" (XGBoost >= 3), or a number.
  if (v.isArray()) return v.numbers();
  if (!v.isString()) return {v.number()};
  std::string s = v.string();
  for (char& c : s)
    if (c == '[' || c == ']' || c == ',') c = ' ';
  std::vector<double> out;
  const char* p = s.c_str();
  while (*p) {
    char* end = nullptr;
    double d = std::strtod(p, &end);
    if (end == p) {
      ++p;
      continue;
    }
    out.push_back(d);
    p = end;
  }
  if (out.empty()) fail("could not parse base_score '" + v.string() + "'");
  return out;
}

double probToMargin(const std::string& objective, double p) {
  // Note: binary:logitraw stores base_score as a margin already.
  if (objective == "binary:logistic" || objective == "reg:logistic") {
    if (!(p > 0 && p < 1)) fail("base_score must be in (0, 1) for objective " + objective);
    return -std::log(1.0 / p - 1.0);
  }
  if (objective == "count:poisson" || objective == "reg:gamma" || objective == "reg:tweedie" ||
      objective == "survival:cox" || objective == "survival:aft") {
    if (!(p > 0)) fail("base_score must be positive for objective " + objective);
    return std::log(p);
  }
  return p;
}

Transform xgboostTransform(const std::string& objective) {
  if (objective == "binary:logistic" || objective == "reg:logistic") return Transform::Sigmoid;
  if (objective == "binary:hinge") return Transform::Hinge;
  if (objective == "multi:softprob") return Transform::Softmax;
  if (objective == "multi:softmax") return Transform::ArgMax;
  if (objective == "reg:quantileerror") return Transform::Sort;
  if (objective == "count:poisson" || objective == "reg:gamma" || objective == "reg:tweedie" ||
      objective == "survival:cox" || objective == "survival:aft") {
    return Transform::Exp;
  }
  return Transform::Identity;
}

void lowerXGBoostTree(Model& m, const Value& tree) {
  if (const Value* tp = tree.find("tree_param")) {
    if (const Value* slv = tp->find("size_leaf_vector")) {
      if (slv->number() > 1) fail("XGBoost multi-output trees (multi_strategy=multi_output_tree) are not supported");
    }
  }
  const std::vector<double> left = tree["left_children"].numbers();
  const std::vector<double> right = tree["right_children"].numbers();
  const std::vector<double> feat = tree["split_indices"].numbers();
  const std::vector<double> cond = tree["split_conditions"].numbers();
  const std::vector<double> defLeft = tree["default_left"].numbers();
  const size_t n = left.size();
  if (n == 0) fail("XGBoost tree has no nodes");
  if (right.size() != n || feat.size() != n || cond.size() != n || defLeft.size() != n) {
    fail("XGBoost tree arrays have inconsistent lengths");
  }
  std::vector<double> splitType;
  if (const Value* st = tree.find("split_type")) splitType = st->numbers();

  std::vector<SourceNode> src(n);
  for (size_t i = 0; i < n; ++i) {
    SourceNode& s = src[i];
    if (left[i] < 0) {
      s.leaf = true;
      s.value = cond[i];
      s.leafId = static_cast<int32_t>(i);
    } else {
      s.feature = static_cast<int32_t>(feat[i]);
      s.value = static_cast<double>(static_cast<float>(cond[i]));
      s.left = static_cast<int32_t>(left[i]);
      s.right = static_cast<int32_t>(right[i]);
      s.flags = node_flags::kMissingNaN | (defLeft[i] != 0 ? node_flags::kDefaultLeft : 0);
    }
  }
  // Categorical splits.
  if (!splitType.empty()) {
    const Value* catsV = tree.find("categories");
    const Value* nodesV = tree.find("categories_nodes");
    const Value* segV = tree.find("categories_segments");
    const Value* sizeV = tree.find("categories_sizes");
    std::vector<double> cats, catNodes, segs, sizes;
    if (catsV && nodesV && segV && sizeV) {
      cats = catsV->numbers();
      catNodes = nodesV->numbers();
      segs = segV->numbers();
      sizes = sizeV->numbers();
    }
    if (segs.size() != catNodes.size() || sizes.size() != catNodes.size())
      fail("XGBoost category arrays are inconsistent");
    std::unordered_map<int32_t, size_t> nodeToCat;
    for (size_t k = 0; k < catNodes.size(); ++k) nodeToCat[static_cast<int32_t>(catNodes[k])] = k;
    for (size_t i = 0; i < n && i < splitType.size(); ++i) {
      if (splitType[i] == 0 || src[i].leaf) continue;
      auto it = nodeToCat.find(static_cast<int32_t>(i));
      std::vector<double> nodeCats;
      if (it != nodeToCat.end()) {
        size_t beg = static_cast<size_t>(segs[it->second]);
        size_t len = static_cast<size_t>(sizes[it->second]);
        if (beg + len > cats.size()) fail("XGBoost category segment out of range");
        nodeCats.assign(cats.begin() + static_cast<long>(beg), cats.begin() + static_cast<long>(beg + len));
      }
      src[i].flags |= node_flags::kCategorical;
      src[i].bits = bitsetFromCategories(nodeCats);
    }
  }
  appendTree(m, src, 0, [](int32_t ref) { return ref; });
}

std::shared_ptr<Model> loadXGBoost(const Value& doc) {
  auto m = std::make_shared<Model>();
  m->format = ModelFormat::XGBoost;
  m->lessOrEqual = false;
  m->float32Features = true;

  const Value* learnerPtr = doc.find("learner");
  if (!learnerPtr) {
    if (doc.find("tree_info") && doc.find("objective")) {
      fail(
          "this looks like a LightGBM JSON dump (dump_model()); save the model with booster.save_model('model.txt') "
          "instead");
    }
    fail("not an XGBoost model: missing 'learner'. Save with booster.save_model('model.json') or 'model.ubj'");
  }
  const Value& learner = *learnerPtr;
  const Value& lmp = learner["learner_model_param"];
  m->numFeatures = toCount(lmp["num_feature"].number(), "num_feature");
  const int32_t numClass = toCount(lmp["num_class"].number(), "num_class");
  int32_t numTarget = 1;
  if (const Value* nt = lmp.find("num_target")) numTarget = toCount(nt->number(), "num_target");
  m->numGroups = std::max({numClass, numTarget, 1});

  m->objective = learner["objective"]["name"].string();
  m->transform = xgboostTransform(m->objective);
  if (m->transform == Transform::Softmax || m->transform == Transform::ArgMax) {
    if (numClass < 1) fail("multiclass objective without num_class");
  }

  if (const Value* names = learner.find("feature_names")) {
    if (names->type() == Value::Type::Array) {
      for (size_t i = 0; i < names->size(); ++i) m->featureNames.push_back(names->at(i).string());
    }
  }

  // Booster.
  const Value& gb = learner["gradient_booster"];
  const std::string boosterName = gb["name"].string();
  const Value* model = nullptr;
  const Value* weightDrop = nullptr;
  if (boosterName == "gbtree") {
    model = &gb["model"];
    weightDrop = model->find("weight_drop");  // XGBoost >= 3.4 stores DART weights here
  } else if (boosterName == "dart") {
    model = &gb["gbtree"]["model"];
    weightDrop = gb.find("weight_drop");
  } else {
    fail("unsupported XGBoost booster '" + boosterName + "' (only tree boosters are supported)");
  }

  const Value& trees = (*model)["trees"];
  const std::vector<double> treeInfo = (*model)["tree_info"].numbers();
  if (treeInfo.size() != trees.size()) fail("XGBoost tree_info does not match the number of trees");

  // Base margin.
  std::vector<double> base = parseBaseScore(lmp["base_score"]);
  checkOutputsBacked(m->numGroups, trees.size(), base.size());
  if (base.size() == 1) base.resize(static_cast<size_t>(m->numGroups), base[0]);
  if (static_cast<int32_t>(base.size()) != m->numGroups) fail("base_score length does not match the number of outputs");
  m->baseMargin.resize(base.size());
  for (size_t g = 0; g < base.size(); ++g) {
    // XGBoost keeps base_score in float32.
    m->baseMargin[g] = static_cast<float>(probToMargin(m->objective, static_cast<float>(base[g])));
  }

  // Trees per boosting round.
  int32_t numParallel = 1;
  if (const Value* p = model->find("gbtree_model_param")) {
    if (const Value* np = p->find("num_parallel_tree")) numParallel = std::max(1, toCount(np->number(), "num_parallel_tree"));
  }
  // Clamped: a product past int32 can't divide the tree count, so it falls back to one iteration below.
  m->treesPerIteration = static_cast<int32_t>(
      std::min<int64_t>(int64_t{m->numGroups} * numParallel, std::numeric_limits<int32_t>::max()));
  if (const Value* indptr = model->find("iteration_indptr")) {
    std::vector<double> ip = indptr->numbers();
    if (ip.size() >= 2) {
      double step = ip[1] - ip[0];
      bool uniform = step > 0;
      for (size_t i = 1; i < ip.size() && uniform; ++i) uniform = (ip[i] - ip[i - 1]) == step;
      if (uniform) m->treesPerIteration = toCount(step, "iteration_indptr", 1);
    }
  }

  size_t totalNodes = 0;
  for (size_t t = 0; t < trees.size(); ++t) totalNodes += trees.at(t)["left_children"].size();
  m->nodes.reserve(totalNodes);
  for (size_t t = 0; t < trees.size(); ++t) {
    lowerXGBoostTree(*m, trees.at(t));
    m->treeGroups.push_back(toCount(treeInfo[t], "tree_info"));
  }
  if (m->numTrees() % static_cast<size_t>(m->treesPerIteration) != 0) {
    // Irregular layout: treat the whole ensemble as one iteration.
    m->treesPerIteration = std::max<int32_t>(1, static_cast<int32_t>(m->numTrees()));
  }

  if (weightDrop) {
    std::vector<double> w = weightDrop->numbers();
    if (!w.empty()) {
      if (w.size() != m->numTrees()) fail("DART weight_drop does not match the number of trees");
      bool allOne = std::all_of(w.begin(), w.end(), [](double x) { return x == 1.0; });
      if (!allOne) m->treeWeights = std::move(w);
    }
  }
  return m;
}

// ---------------------------------------------------------------------------
// LightGBM
// ---------------------------------------------------------------------------

struct KeyValues {
  std::unordered_map<std::string, std::string> values;
  std::vector<std::string> flags;  // bare lines without '=' (e.g. "average_output")

  const std::string* get(const std::string& k) const {
    auto it = values.find(k);
    return it == values.end() ? nullptr : &it->second;
  }
  const std::string& require(const std::string& k, const std::string& ctx) const {
    const std::string* v = get(k);
    if (!v) fail("LightGBM model is missing '" + k + "' in " + ctx);
    return *v;
  }
};

std::vector<double> parseDoubles(const std::string& s) {
  std::vector<double> out;
  const char* p = s.c_str();
  while (*p) {
    while (*p == ' ' || *p == '\t') ++p;
    if (!*p) break;
    char* end = nullptr;
    double d = std::strtod(p, &end);
    if (end == p) {
      // LightGBM writes "inf"/"-inf"/"nan" variants strtod already handles;
      // anything else is malformed.
      fail("could not parse number in LightGBM model near '" + std::string(p).substr(0, 20) + "'");
    }
    out.push_back(d);
    p = end;
  }
  return out;
}

std::vector<int64_t> parseInts(const std::string& s) {
  std::vector<int64_t> out;
  const char* p = s.c_str();
  while (*p) {
    while (*p == ' ' || *p == '\t') ++p;
    if (!*p) break;
    char* end = nullptr;
    long long v = std::strtoll(p, &end, 10);
    if (end == p) fail("could not parse integer in LightGBM model");
    out.push_back(v);
    p = end;
  }
  return out;
}

std::vector<std::string> splitWords(const std::string& s) {
  std::vector<std::string> out;
  std::istringstream is(s);
  std::string w;
  while (is >> w) out.push_back(w);
  return out;
}

void lowerLightGBMTree(Model& m, const KeyValues& kv, int32_t treeIndex) {
  const std::string ctx = "Tree=" + std::to_string(treeIndex);
  if (const std::string* lin = kv.get("is_linear")) {
    if (parseCount(*lin, "is_linear") != 0) fail("LightGBM linear trees (linear_tree=true) are not supported");
  }
  const int64_t numLeaves = std::atoll(kv.require("num_leaves", ctx).c_str());
  if (numLeaves < 1) fail("LightGBM tree has no leaves");
  const std::vector<double> leafValue = parseDoubles(kv.require("leaf_value", ctx));
  if (static_cast<int64_t>(leafValue.size()) != numLeaves) fail("LightGBM leaf_value length mismatch in " + ctx);

  const int64_t numInternal = numLeaves - 1;
  std::vector<SourceNode> src(static_cast<size_t>(numInternal + numLeaves));
  // Source layout: internal nodes [0, numInternal), leaves after.
  for (int64_t l = 0; l < numLeaves; ++l) {
    SourceNode& s = src[static_cast<size_t>(numInternal + l)];
    s.leaf = true;
    s.value = leafValue[static_cast<size_t>(l)];
    s.leafId = static_cast<int32_t>(l);
  }
  if (numInternal == 0) {
    appendTree(m, src, 0, [](int32_t r) { return r; });
    return;
  }

  const std::vector<int64_t> feature = parseInts(kv.require("split_feature", ctx));
  const std::vector<double> threshold = parseDoubles(kv.require("threshold", ctx));
  const std::vector<int64_t> decision = parseInts(kv.require("decision_type", ctx));
  const std::vector<int64_t> left = parseInts(kv.require("left_child", ctx));
  const std::vector<int64_t> right = parseInts(kv.require("right_child", ctx));
  const size_t ni = static_cast<size_t>(numInternal);
  if (feature.size() != ni || threshold.size() != ni || decision.size() != ni || left.size() != ni ||
      right.size() != ni) {
    fail("LightGBM tree arrays have inconsistent lengths in " + ctx);
  }
  std::vector<int64_t> catBoundaries, catThreshold;
  if (const std::string* nc = kv.get("num_cat")) {
    if (parseCount(*nc, "num_cat") > 0) {
      catBoundaries = parseInts(kv.require("cat_boundaries", ctx));
      catThreshold = parseInts(kv.require("cat_threshold", ctx));
    }
  }

  for (size_t i = 0; i < ni; ++i) {
    SourceNode& s = src[i];
    s.feature = static_cast<int32_t>(feature[i]);
    s.left = static_cast<int32_t>(left[i]);
    s.right = static_cast<int32_t>(right[i]);
    const int64_t dt = decision[i];
    const bool categorical = (dt & 1) != 0;
    const bool defaultLeft = (dt & 2) != 0;
    const int missingType = static_cast<int>((dt >> 2) & 3);  // 0 none, 1 zero, 2 NaN
    if (defaultLeft) s.flags |= node_flags::kDefaultLeft;
    if (categorical) {
      s.flags |= node_flags::kCategorical | node_flags::kCatInSetLeft;
      const int64_t catIdx = static_cast<int64_t>(threshold[i]);
      if (catIdx < 0 || static_cast<size_t>(catIdx + 1) >= catBoundaries.size())
        fail("LightGBM categorical split index out of range");
      const int64_t b = catBoundaries[static_cast<size_t>(catIdx)];
      const int64_t e = catBoundaries[static_cast<size_t>(catIdx + 1)];
      if (b < 0 || e < b || static_cast<size_t>(e) > catThreshold.size()) fail("LightGBM category bitset out of range");
      for (int64_t k = b; k < e; ++k) s.bits.push_back(static_cast<uint32_t>(catThreshold[static_cast<size_t>(k)]));
    } else {
      s.value = threshold[i];
      if (missingType == 2)
        s.flags |= node_flags::kMissingNaN;
      else if (missingType == 1)
        s.flags |= node_flags::kMissingZero;
    }
  }
  const int32_t nInternal32 = static_cast<int32_t>(numInternal);
  appendTree(m, src, 0, [nInternal32](int32_t ref) {
    // Non-negative: internal node; negative: ~leafIndex.
    return ref >= 0 ? ref : nInternal32 + ~ref;
  });
}

void applyLightGBMObjective(Model& m, const std::string& objectiveLine) {
  const std::vector<std::string> words = splitWords(objectiveLine);
  m.objective = words.empty() ? "" : words[0];
  bool sqrt = false;
  double sigmoid = 1.0;
  for (size_t i = 1; i < words.size(); ++i) {
    if (words[i] == "sqrt") sqrt = true;
    if (words[i].rfind("sigmoid:", 0) == 0) sigmoid = std::strtod(words[i].c_str() + 8, nullptr);
  }
  const std::string& o = m.objective;
  m.sigmoidScale = 1.0;
  if (o == "binary" || o == "multiclassova") {
    m.transform = Transform::Sigmoid;
    m.sigmoidScale = sigmoid;
  } else if (o == "multiclass") {
    m.transform = Transform::Softmax;
  } else if (o == "cross_entropy" || o == "xentropy") {
    m.transform = Transform::Sigmoid;
  } else if (o == "cross_entropy_lambda" || o == "xentlambda") {
    m.transform = Transform::Log1pExp;
  } else if (o == "poisson" || o == "gamma" || o == "tweedie") {
    m.transform = Transform::Exp;
  } else if (sqrt) {
    m.transform = Transform::SignedSquare;
  } else {
    m.transform = Transform::Identity;
  }
}

std::shared_ptr<Model> loadLightGBM(const char* data, size_t size) {
  auto m = std::make_shared<Model>();
  m->format = ModelFormat::LightGBM;
  m->lessOrEqual = true;
  m->float32Features = false;

  KeyValues header;
  KeyValues tree;
  bool inTree = false;
  int32_t treeIndex = -1;
  int32_t treesSeen = 0;
  bool headerDone = false;

  auto finishTree = [&]() {
    if (!inTree) return;
    if (!headerDone) fail("LightGBM tree before header");
    lowerLightGBMTree(*m, tree, treeIndex);
    m->treeGroups.push_back(treesSeen % m->treesPerIteration);
    ++treesSeen;
    tree = KeyValues();
    inTree = false;
  };
  auto finishHeader = [&]() {
    if (headerDone) return;
    headerDone = true;
    const std::string* nc = header.get("num_class");
    m->numGroups = nc ? std::max(1, parseCount(*nc, "num_class")) : 1;
    const std::string* tpi = header.get("num_tree_per_iteration");
    m->treesPerIteration = tpi ? std::max(1, parseCount(*tpi, "num_tree_per_iteration")) : m->numGroups;
    if (m->treesPerIteration != m->numGroups) fail("LightGBM num_tree_per_iteration does not match num_class");
    const int32_t maxFeatureIdx = parseCount(header.require("max_feature_idx", "header"), "max_feature_idx", -1);
    if (maxFeatureIdx == std::numeric_limits<int32_t>::max()) fail("invalid max_feature_idx in model");
    m->numFeatures = maxFeatureIdx + 1;
    if (const std::string* obj = header.get("objective")) applyLightGBMObjective(*m, *obj);
    if (const std::string* names = header.get("feature_names")) m->featureNames = splitWords(*names);
    m->averageOutput = std::find(header.flags.begin(), header.flags.end(), "average_output") != header.flags.end();
  };

  size_t pos = 0;
  bool sawEnd = false;
  bool sawAnything = false;
  while (pos < size) {
    size_t eol = pos;
    while (eol < size && data[eol] != '\n') ++eol;
    size_t lineEnd = eol;
    if (lineEnd > pos && data[lineEnd - 1] == '\r') --lineEnd;
    std::string_view line(data + pos, lineEnd - pos);
    pos = eol + 1;
    if (line.empty()) continue;
    sawAnything = true;

    if (line == "end of trees") {
      finishTree();
      sawEnd = true;
      break;
    }
    if (line.rfind("Tree=", 0) == 0) {
      finishHeader();
      finishTree();
      inTree = true;
      treeIndex = parseCount(std::string(line.substr(5)), "tree index");
      continue;
    }
    size_t eq = line.find('=');
    KeyValues& target = inTree ? tree : header;
    if (eq == std::string_view::npos) {
      target.flags.emplace_back(line);
    } else {
      target.values[std::string(line.substr(0, eq))] = std::string(line.substr(eq + 1));
    }
  }
  if (!sawAnything) fail("empty LightGBM model");
  finishHeader();
  if (!sawEnd) finishTree();
  if (m->numTrees() % static_cast<size_t>(m->treesPerIteration) != 0)
    fail("LightGBM tree count is not a multiple of num_tree_per_iteration");
  // Sized only once the trees show how many outputs there really are.
  checkOutputsBacked(m->numGroups, m->numTrees(), 0);
  m->baseMargin.assign(static_cast<size_t>(m->numGroups), 0.0);
  return m;
}

// ---------------------------------------------------------------------------
// Format detection
// ---------------------------------------------------------------------------

enum class Detected { XGBoostJson, XGBoostUbj, LightGBM };

Detected detect(const uint8_t* data, size_t size, const std::string& hint) {
  std::string h;
  for (char c : hint) h.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  if (h == "lightgbm" || h == "lgb" || h == "lgbm" || h == "txt" || h == "text") return Detected::LightGBM;
  if (h == "ubj" || h == "ubjson") return Detected::XGBoostUbj;
  if (h == "json") return Detected::XGBoostJson;

  size_t i = 0;
  if (size >= 3 && data[0] == 0xEF && data[1] == 0xBB && data[2] == 0xBF) i = 3;  // BOM
  while (i < size && (data[i] == ' ' || data[i] == '\n' || data[i] == '\r' || data[i] == '\t')) ++i;
  if (i < size && data[i] == '{') {
    if (i + 1 < size) {
      uint8_t c = data[i + 1];
      if (c == '"' || c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == '}') return Detected::XGBoostJson;
    }
    return Detected::XGBoostUbj;
  }
  if (h == "xgboost" || h == "xgb") fail("data does not look like an XGBoost JSON/UBJSON model");
  std::string_view text(reinterpret_cast<const char*>(data) + i, std::min<size_t>(size - i, 1 << 16));
  if (text.rfind("tree", 0) == 0 || text.find("\nTree=") != std::string_view::npos) return Detected::LightGBM;
  fail("unrecognized model format: expected an XGBoost JSON/UBJSON model or a LightGBM text model");
}

}  // namespace

std::shared_ptr<Model> loadModel(const uint8_t* data, size_t size, const std::string& formatHint) {
  if (data == nullptr || size == 0) fail("model data is empty");
  std::shared_ptr<Model> m;
  switch (detect(data, size, formatHint)) {
    case Detected::XGBoostJson:
      m = loadXGBoost(parseJson(reinterpret_cast<const char*>(data), size));
      break;
    case Detected::XGBoostUbj:
      m = loadXGBoost(parseUbjson(data, size));
      break;
    case Detected::LightGBM:
      m = loadLightGBM(reinterpret_cast<const char*>(data), size);
      break;
  }
  m->nodes.shrink_to_fit();
  m->validate();
  m->compile();
  return m;
}

std::shared_ptr<Model> loadModelFromFile(const std::string& path, const std::string& formatHint) {
  std::string p = path;
  if (p.rfind("file://", 0) == 0) p = p.substr(7);
  std::ifstream in(p, std::ios::binary);
  if (!in) fail("could not open model file '" + p + "'");
  std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  std::string hint = formatHint;
  if (hint.empty()) {
    auto dot = p.find_last_of('.');
    if (dot != std::string::npos) {
      std::string ext = p.substr(dot + 1);
      if (ext == "ubj" || ext == "json" || ext == "txt") hint = ext;
    }
  }
  return loadModel(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), hint);
}

}  // namespace forest

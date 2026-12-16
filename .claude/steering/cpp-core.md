# C++ core (`cpp/ForestModel.*`, `cpp/ModelLoader.cpp`, `cpp/JsonValue.*`)

These three files must stay **C++17** and dependency-free (`test/cpp` compiles them with
`CMAKE_CXX_STANDARD 17` and `-Wall -Wextra -Wpedantic`).

## Load pipeline

`loadModel(data, size, hint)`:
1. `detect()`: the hint wins (`lightgbm|lgb|lgbm|txt|text`, `ubj|ubjson`, `json`). Otherwise skip
   a BOM and whitespace; `{` followed by `"`/whitespace/`}` means JSON, any other `{` means UBJSON,
   and a leading `tree` or `\nTree=` means LightGBM. `loadModelFromFile` derives the hint from the
   `.ubj/.json/.txt` extension and strips `file://`.
2. Parse and lower: `loadXGBoost(Value)` or `loadLightGBM(text)`. Each tree goes through
   `appendTree()`, which re-emits nodes in **depth-first pre-order**, detects cycles and dangling
   refs, and records the exact max depth.
3. `nodes.shrink_to_fit()`, `validate()`, `compile()`.

Unsupported inputs fail at load with a clear message: `gblinear`, XGBoost
`multi_output_tree` (`size_leaf_vector > 1`), LightGBM `is_linear`, and LightGBM `dump_model()`
JSON. Keep that "fail loudly at load" behavior for anything new you don't support. These are
gaps, not decisions: [roadmap.md](roadmap.md) has the plan for each.

## `Model` invariants (enforced by `validate()`; `compile()` and traversal rely on them)

- Trees are contiguous in `nodes`; `treeRoots` is strictly increasing.
- **Leaves point to themselves** (`left == right == own index`, `feature == 0`, `kLeaf` flag).
  Lockstep traversal steps a fixed number of times, and stepping from a leaf is a no-op.
- Children always point **forward** within the same tree. That guarantees termination and allows
  a single forward pass for depth computation.
- `treeDepths[t]` equals the exact longest root-to-leaf path. The dense walk takes exactly this many steps.
- Split feature indices are in `[0, numFeatures)`; category bitsets are within `catBits`.
- `baseMargin.size() == numGroups`, `treeGroups[t] < numGroups`, and `treeWeights` is empty or has one entry per tree.

If you add node data, extend `validate()` too. Hostile or corrupt files must be rejected
there, not crash in predict. See [untrusted-input.md](untrusted-input.md).

## Parity semantics (why outputs match Python)

| | XGBoost | LightGBM |
|---|---|---|
| Compare | `x < split`, features and thresholds as **float32** (`float32Features`) | `x <= threshold` in float64 (`lessOrEqual`) |
| Missing | NaN → `default_left` (`kMissingNaN` always set) | per node from `decision_type`: none (NaN→0), zero (`|x|<=1e-35`, `kMissingZero`), NaN |
| Categorical | in-set goes **right**; NaN → default; negative/inf → left | in-set goes **left** (`kCatInSetLeft`); NaN, negative or inf → right |
| Base score | `base_score` (string `"5E-1"`, `"[..]"` or number) → margin via link fn (except `binary:logitraw`), stored as float32 | 0 |
| Leaf id | XGBoost node id | LightGBM leaf index |
| Extras | DART `weight_drop` (gbtree model in ≥3.4, or `dart` wrapper in older versions); RF via `num_parallel_tree` / `iteration_indptr` | `average_output` (RF) divides transformed output by used iterations but **not** raw scores |

Transforms are in the `Transform` enum and `applyTransform()`. The mapping from objectives lives in
`xgboostTransform()` / `probToMargin()` and `applyLightGBMObjective()` (handles `sigmoid:` and
`sqrt` suffixes on the objective line).

## Performance design (don't regress)

- `kRowBlock = 64` rows per block. Each tree is walked by the whole block while hot in cache.
- `kLanes = 8` rows walked in lockstep per dense tree (`walkDense`).
- Fewer than `kSmallBatch = 4` rows: `accumulateRowAcrossTrees` interleaves 8 *trees* instead.
  It must add leaf values **in tree order** so results are bit-identical to the batch path.
- Dense layout (`compile`, depth ≤ `kDefaultMaxDenseDepth = 8`): complete binary heap, child =
  `2i+1+dir`, shallow leaves replicated down as padding (`denseRef = -1`). `DenseNodeF32` (8 bytes)
  is used when `float32Features`; the top bit of `feature` (`kSlowBit`) marks slow-path splits.
- Deeper trees use the pointer layout (`findLeaf` / `step`) so short paths finish early.
- Hot step is branch-free (mask select). Categorical, zero-as-missing and NaN go to the
  `FOREST_NOINLINE` `slowStep` / `denseSlowDirection`.
- float64 input to an XGBoost model is converted to float32 once per block when
  `numFeatures <= 4 * trees` (`convertRowsToFloat`).
- `parallelRows`: `numThreads <= 0` is automatic (about 2M node visits per thread, capped at 8 threads).
  Chunks are aligned to `kRowBlock` so results don't depend on thread count.

Measure with `npm run bench -- <model> <rows>` (`test/cpp/bench.cpp`).

## Adding a model feature / objective

1. Add a fixture case to `scripts/generate_fixtures.py` (`xgb_case` / `lgb_case`) and regenerate
   (requires Python xgboost/lightgbm/numpy). Commit the new fixture files.
2. Parse it in `ModelLoader.cpp`; map new node semantics onto `node_flags` or extend them.
3. Extend `validate()` for any new indices or sizes.
4. Handle it in **both** layouts (and both dense node types) in `ForestModel.cpp`.
5. `npm run test:cpp`, then the sanitizer build. Update `docs/supported-models.md` and the README table.

## JsonValue

A DOM that stores all-numeric arrays compactly as `NumberArray` (`std::vector<double>`). It accepts
non-standard `NaN`/`Infinity`. UBJSON handles the optimized `$type#count` containers XGBoost writes.
Use `find()` for optional keys; `operator[]` throws on a missing key, which produces the loader's errors.

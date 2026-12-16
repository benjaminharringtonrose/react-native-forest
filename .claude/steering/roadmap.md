# Scope and roadmap

**Nothing is out of scope.** Anything the docs list as unsupported, untested or "not yet" is a
gap to close, not a decision. If a request asks for one of these, it fits the project. Point to
the matching item here and follow its approach.

"100% support" means:

1. Every model that XGBoost, LightGBM, CatBoost and scikit-learn tree ensembles can save loads, and
   predicts what the library itself predicts.
2. Every prediction output those libraries offer is available: predictions, raw margins, leaf
   indices and SHAP values.
3. It runs everywhere React Native runs: iOS, Android, web, Expo development builds, other React
   Native platforms, older React Native versions, and the old architecture.

Until an item ships, the loader keeps rejecting it with a clear error (see
[cpp-core.md](cpp-core.md)). Each item ships on its own, in its own PR.

## Rules for every item

- **Fixture first.** Add fixtures that cover the feature to `scripts/generate_fixtures.py` (or a
  new generator for a new library), and confirm the exact file layout from a real saved model
  before writing the loader. Field names below come from upstream docs and source; the fixture is
  the authority.
- **Parity at the existing tolerances** unless the item says otherwise, and bit-identical across
  threads, row-by-row, strides and both layouts.
- **Fail loudly** for any sub-case not handled yet.
- **Docs in the same PR:** move the item out of "Not supported" in `docs/supported-models.md`,
  update the README table and `docs/troubleshooting.md`, and add API changes to
  `docs/api-reference.md` (and the four other places CLAUDE.md lists).
- **Size and speed:** check that the existing bench numbers don't regress
  (see [docs-and-claims.md](docs-and-claims.md)). If a feature needs extra per-node data, keep it
  out of the hot node structs.

## Phase 0: foundations

These unblock or protect everything after them. Details in [untrusted-input.md](untrusted-input.md).

| Item | Size | Approach | Done when |
|---|---|---|---|
| Fix unbounded allocation from LightGBM `num_class` | S | Cap header counts; range-check every number before casting to an integer | `errorCases()` covers it; ASan run with an allocation cap passes |
| Fuzz target | M | libFuzzer on `forest::loadModel` (all formats, seeded with fixtures), plus predicting one row; run in CI for a fixed time | Runs in CI; findings fixed |
| Cap explicit `numThreads` | S | Clamp to the hardware concurrency, and stop the pool safely if a thread fails to start | Test with a huge `numThreads` |
| Pinned-version fixtures | M | A second generator or CI job that produces fixtures with old releases (XGBoost 1.7 and 2.x, older LightGBM) | Real 1.x/2.x files are covered, not only `legacy_variant()` |
| Reproducible benchmarks | S | Commit the script that trains the 500-tree benchmark models | Every speed number in the docs can be re-measured from the repo |

## Phase 1: every XGBoost and LightGBM model loads

| Item | Size | Approach | Notes |
|---|---|---|---|
| LightGBM `dump_model()` JSON | S–M | Parse the nested `tree_structure` with `JsonValue` and lower it through `appendTree()`. Read `decision_type`, `missing_type`, `default_left`, and categorical thresholds written as `"1\|\|3\|\|5"` | Detection already exists; it rejects today |
| XGBoost `gblinear` | M | A linear path beside the trees: a weight per feature per output plus a bias, then the usual transform. Check with a fixture how XGBoost treats missing values in a linear model | Leaf indices don't exist for linear models; reject `predictLeaf` with a clear message, as XGBoost does |
| XGBoost multi-output trees (`multi_strategy="multi_output_tree"`) | M–L | Vector leaves (`size_leaf_vector > 1`): the walk is unchanged; accumulation adds K values per leaf. Store leaf vectors out of line so ordinary nodes stay small | Touches accumulation in both layouts and both dense node types |
| LightGBM linear trees (`linear_tree=True`) | M–L | Each leaf has a constant plus coefficients over some features. The leaf value depends on the row, so accumulation needs the row. Confirm the NaN fallback with a fixture | Keeps the plain-tree fast path untouched; linear leaves go through the slow path |
| XGBoost deprecated binary format (`save_raw()` on 1.7/2.0, old `.model` files) | L | A separate reader for the legacy binary layout (learner params, gbtree params, then trees), lowered to the same `Model` | Needs pinned-version fixtures from Phase 0 |

## Phase 2: every prediction output

| Item | Size | Approach | Notes |
|---|---|---|---|
| Node cover / counts | S–M | Load XGBoost `sum_hessian` and LightGBM `internal_count` / `leaf_count` into a side array, only when needed | Needed by SHAP; keep it out of `Node` / `DenseNode` |
| Approximate contributions (Saabas, XGBoost `approx_contribs=True`) | S | Walk the path and attribute each change in expected value to the split feature | Easy first step, shares output layout with TreeSHAP |
| SHAP contributions (`pred_contribs` / LightGBM `pred_contrib`) | L | Port TreeSHAP (path-dependent) as each library implements it, including how XGBoost handles float32 and DART weights. Output layout: one value per feature plus a bias column, per output group | New API: `predictContributions()` and an async variant. Agree a tolerance first, measured against the libraries' own output on the fixtures |
| SHAP interactions (XGBoost `pred_interactions`) | L | Built on TreeSHAP | LightGBM has no equivalent |
| LightGBM prediction early stopping (`pred_early_stop`) | S | Margin-based early exit per row, with `pred_early_stop_freq` and `pred_early_stop_margin` options | Changes results by design, so it's off by default, as in LightGBM |

## Phase 3: every React Native target

| Item | Size | Approach | Notes |
|---|---|---|---|
| Expo development builds | S | CI job: an Expo app with `expo prebuild` plus Android and iOS builds; troubleshooting notes | Expo Go can never load custom native code. Web (below) covers Expo web |
| Older React Native (below 0.87) | M | Build the example on each minor from 0.76 (pure C++ autolinking) in a CI matrix; lower the `peerDependencies` floor to what passes | iOS before 0.87 is CocoaPods only (no SwiftPM); check `codegenConfig.ios.modulesProvider` support per version |
| Old architecture | M–L | A bridge module per platform that installs the JSI bindings (`installForest`) when the runtime is available | **Decision needed:** this needs Objective-C++ and Java/Kotlin glue, which conflicts with CLAUDE.md's "pure C++, no Java/Kotlin/Obj-C logic" rule. Only for React Native versions that still ship the old architecture |
| Web (react-native-web, Expo web) | L | Compile the C++17 core to WebAssembly (Emscripten), and use it from `src/index.ts` when `globalThis.__forest` is missing. Async predict in a Web Worker | **Decision needed:** browsers limit synchronous WebAssembly compilation on the main thread by module size. If the module is over the limit, the API needs an async `ready()` before sync calls. Input is copied into WebAssembly memory (no zero-copy) |
| macOS, visionOS, tvOS | M | Platforms in the podspec and `Package.swift`; CI builds | The C++ is portable; mostly build configuration |
| Windows (react-native-windows) | M–L | React Native Windows supports C++ TurboModules; package the core and `installForest` for it | Separate build system (MSBuild / vcxproj) |

## Phase 4: more libraries

| Item | Size | Approach | Notes |
|---|---|---|---|
| scikit-learn ensembles (`RandomForest*`, `ExtraTrees*`, `GradientBoosting*`, `HistGradientBoosting*`, `DecisionTree*`, `IsolationForest`) | M–L | scikit-learn has no portable file format, only pickle. Ship a small Python exporter that writes a documented JSON format, and a loader for it. Parity against `predict` / `predict_proba` / `decision_function` | **Decision needed:** our own JSON schema, or emit XGBoost-compatible JSON so the existing loader reads it. Decision trees and forests compare float32 features against float64 thresholds with `<=`; `HistGradientBoosting*` has its own missing-value and categorical rules. Confirm both with fixtures |
| CatBoost | L | Load `save_model(format="json")`. Oblivious (symmetric) trees: each level has one split for the whole tree, so the leaf index is a bit pattern. Very fast to evaluate | Numeric features first, then one-hot categoricals. **CTR (target-statistic) categoricals are a separate XL item:** they hash category strings and need CatBoost's hash functions and stored CTR tables |
| ONNX `TreeEnsemble` import | M | Load `.onnx` tree ensembles (`TreeEnsembleRegressor` / `TreeEnsembleClassifier`) for users who already converted | Matches ONNX Runtime's semantics, not the training library's |

## Suggested order

1. Phase 0, then the Phase 1 items in table order (smallest first).
2. SHAP (Phase 2), since it's the most requested output for tabular models.
3. Expo and older React Native (cheap, widen adoption), then web.
4. scikit-learn, then CatBoost numeric and one-hot, then CatBoost CTRs.

## Open decisions

These need the maintainer before the item starts:

- **Old architecture:** allow Objective-C++ and Java/Kotlin glue for it, or don't support it.
- **Web API:** how sync `loadModel` / `predict` behave before WebAssembly is ready.
- **SHAP tolerance:** what counts as parity for TreeSHAP.
- **scikit-learn export format:** our own schema or XGBoost-compatible JSON.
- **Binary size:** whether SHAP, linear models and other libraries are always compiled in, or
  can be left out (for example with compile-time flags), to keep the default package small.

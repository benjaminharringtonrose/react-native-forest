---
title: How it works
group: Internals
---

# How it works

```
JS  src/index.ts, src/ForestModel.ts
 │   loadModel(), ForestModel.predict(), …
 ▼
globalThis.__forest            JSI host functions        cpp/ForestJsi.cpp
 │   models are jsi::HostObjects; typed arrays read in place
 ▼
forest::Model                  compiled trees, predict    cpp/ForestModel.*
 ▲
cpp/ModelLoader.cpp            XGBoost JSON/UBJSON + LightGBM text → Model
cpp/JsonValue.cpp              JSON + UBJSON parser
```

## The TurboModule

`NativeForestModule` is a **pure C++ TurboModule**: it has no Objective-C, Java or Kotlin. Its only method is `install()`, which defines `globalThis.__forest` in the JS runtime. From then on, JavaScript calls C++ directly through JSI, without the TurboModule method dispatch.

- **Android:** `react-native.config.js` points autolinking at `cpp/CMakeLists.txt`. The sources are compiled into the app's `libappmodules.so`, and the generated `autolinking.cpp` registers the module.
- **iOS:** the same sources are compiled by `Package.swift` (Swift Package Manager apps) or the podspec (CocoaPods apps). `codegenConfig.ios.modulesProvider` maps the module name `Forest` to `ForestModuleProvider`, a small Objective-C++ class that creates the C++ module.

## JSI bindings

`installForest()` creates the `__forest` object: the four loaders and `version`. Each loaded model is a `jsi::HostObject` that owns a `std::shared_ptr<forest::Model>`.

- **Inputs.** A typed array's `ArrayBuffer` is read directly, honouring the byte offset and length of the view. Number arrays are converted into a temporary buffer.
- **Outputs.** Results are written straight into a new `Float64Array`.
- **Async.** The input is copied, and the work runs on a detached `std::thread` holding its own `shared_ptr` to the model. The promise is settled back on the JS thread through React Native's `CallInvoker`. Because the thread holds a reference, `dispose()` during the call is safe.
- **Errors.** C++ exceptions become JS `Error`s with a `[react-native-forest]` prefix.

## Loading

The loader detects the format from the first bytes. A `{` followed by a quote or whitespace means JSON, and any other `{` means UBJSON. A `tree` header means LightGBM text.

- **XGBoost** models are parsed into a small DOM by a purpose-built JSON/UBJSON parser that stores numeric arrays compactly. The loader reads both the 1.x layouts and the newer 2.x/3.x ones, including vector `base_score`, DART weights and categorical segments.
- **LightGBM** text is parsed line by line, including `decision_type` bit flags for missing-value handling and categorical bitsets.

Every tree is checked before use: children must point forward, indices must be in range, there must be no cycles and the arrays must be consistent. A corrupt or hostile file is rejected at load time rather than crashing at prediction time. The validated trees are then compiled into the layouts described in [Performance](#performance).

## Model semantics

These details are what make predictions match Python exactly:

- **XGBoost**
  - Comparisons use float32 features (`x < split`), as XGBoost does.
  - `base_score` is converted to a margin with the objective's link function, except for `binary:logitraw`.
  - DART tree weights are applied.
  - In categorical splits, the categories in the set go right.
- **LightGBM**
  - Comparisons use `x <= threshold` in float64.
  - The per-node missing type (none, zero or NaN) and default direction are honoured.
  - In categorical splits, the categories in the set go left, and NaN or negative values go right.
  - `average_output` (random forest) is applied to transformed outputs but not to raw scores, matching LightGBM.

## Thread safety

A compiled model is immutable, so any number of threads can predict with it at once. Batch threading splits rows on fixed 64-row boundaries, so results don't depend on the thread count.

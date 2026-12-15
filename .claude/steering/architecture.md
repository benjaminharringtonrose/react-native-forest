# Architecture

## Call flow

```
App JS
  └─ src/index.ts            loadModel / loadModelAsync / loadModelFromFile[Async] / nativeVersion
       └─ forest()           lazily require('./NativeForest').install() once, then cache globalThis.__forest
  └─ src/ForestModel.ts      wraps a NativeForestModel; adds predictOne / predictRows / toRow / toMatrix
       │
       ▼  (plain JSI calls, no bridge, no TurboModule arg conversion)
globalThis.__forest          cpp/ForestJsi.cpp: installForest()
  ├─ loadModel*(source|path, hint?) → ModelHostObject (jsi::HostObject owning shared_ptr<forest::Model>)
  └─ version
ModelHostObject
  ├─ metadata getters (format, objective, numFeatures, numOutputs, numTrees, numIterations,
  │                   treesPerIteration, featureNames, memoryUsage, isDisposed)
  ├─ predict / predictLeaf             sync, typed arrays read in place
  ├─ predictAsync / predictLeafAsync   input copied, detached std::thread, settled via dispatcher
  └─ dispose                           resets the shared_ptr
       │
       ▼
forest::Model                cpp/ForestModel.{h,cpp}: immutable after load; thread-safe predict
       ▲
forest::loadModel            cpp/ModelLoader.cpp: detect → parse → lower → validate() → compile()
  ├─ XGBoost JSON / UBJSON   via cpp/JsonValue.cpp (parseJson / parseUbjson)
  └─ LightGBM text           line-by-line key=value parser
```

## React Native integration

`NativeForestModule` (`cpp/NativeForestModule.*`) is a pure C++ TurboModule named `Forest` with one
method, `install()`. It passes `installForest` a dispatcher that wraps a **weak** `CallInvoker`
and calls `invokeAsync`. That dispatcher is how background work gets back onto the JS thread.

- **Android**: no Gradle project in this repo. `react-native.config.js` sets `sourceDir: 'cpp'`,
  `cxxModuleCMakeListsPath`, `cxxModuleHeaderName: 'NativeForestModule'`. The app's
  `libappmodules.so` compiles `cpp/CMakeLists.txt` (links `jsi`, `reactnative` prefab targets).
  Pure C++ autolinking (`isPureCxxDependency`) exists since RN 0.76; the package's floor is
  RN 0.87 via `peerDependencies`, and only 0.89 is tested.
- **iOS**: two build descriptions that must stay in sync (C++20, -O3, `cpp/` header path):
  - `Package.swift` for SwiftPM apps (RN ≥ 0.87). RN treats it as *self-managed* and aliases
    the repo at `<app>/ios/build/generated/autolinking/libs/ReactNativeForest`. The
    `../../../../xcframeworks` and `../../../ios` dependency paths are relative to that alias.
    Package, product and target names must equal `swiftpmConfig.name` in package.json. The
    target path is the package root, so every top-level entry except `cpp/` and `ios/` is
    excluded dynamically; otherwise SwiftPM picks up `example/` files as resources.
  - `react-native-forest.podspec` for CocoaPods apps globs `ios/**` + `cpp/**`.
  `package.json` `codegenConfig.ios.modulesProvider` maps `Forest` → `ForestModuleProvider`
  (`ios/ForestModuleProvider.mm`), which constructs the C++ module.
- `NativeForestModule.h` includes only `ReactCommon/TurboModule.h` + `CallInvoker.h` when
  available, because the umbrella header pulls in fbjni on Android.

`src/index.ts` requires `./NativeForest` lazily so that importing the package where the native
module is missing (tests, web) doesn't throw at import time. `test/jsi` relies on this: it sets
`globalThis.__forest` directly and never touches `TurboModuleRegistry`.

## Data model (summary; details in cpp-core.md)

- `Model` holds a flat `nodes` vector (all trees, depth-first pre-order), per-tree metadata
  (`treeRoots`, `treeDepths`, `treeGroups`, optional `treeWeights` for DART), `baseMargin` per
  output group, a `Transform`, and flags `lessOrEqual` (LightGBM) / `float32Features` (XGBoost).
- `compile()` adds the dense heap layout for trees of depth ≤ 8.
- Output groups: `numGroups` = classes for multiclass, else 1. `treesPerIteration` =
  groups × parallel trees (XGBoost RF) and drives `iterationBegin/End`.

## Package build outputs

`npm run build` → `lib/module` (ESM), `lib/commonjs` (node16 CJS), `lib/typescript` (d.ts).
`package.json` `react-native`/`source` point at `src/index.ts`, so Metro consumes TS source directly.
`lib/commonjs` is what `test/jsi/jsi_test.js` loads to test the compiled wrapper.

## Platforms

iOS + Android only, New Architecture only, RN ≥ 0.87 (devDependency pinned to 0.89.0).
Web is unsupported.

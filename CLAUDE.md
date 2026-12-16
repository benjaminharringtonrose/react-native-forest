# react-native-forest

Runs XGBoost and LightGBM models in React Native over JSI. A pure C++ TurboModule
(no Java/Kotlin/Obj-C logic) installs `globalThis.__forest`; a thin TypeScript
wrapper in `src/` sits on top. The C++ core has no dependencies (own JSON/UBJSON
parser, no libxgboost/liblightgbm) and must match Python's `Booster.predict()`
exactly: predictions, raw margins and leaf indices.

## Layout

| Path | What |
|---|---|
| `src/` | TS API: `index.ts` (loaders, lazy install), `ForestModel.ts` (wrapper class), `types.ts` (public + native types), `NativeForest.ts` (codegen spec, one method `install()`) |
| `cpp/JsonValue.*` | JSON + UBJSON DOM parser (XGBoost models only) |
| `cpp/ModelLoader.cpp` | Format detection, XGBoost/LightGBM → `forest::Model` lowering |
| `cpp/ForestModel.*` | `forest::Model`: validate, compile to dense layout, predict, transforms |
| `cpp/ForestJsi.*` | JSI bindings: `installForest()`, `ModelHostObject`, async via detached threads |
| `cpp/NativeForestModule.*` | TurboModule shim: `install()` → `installForest(rt, CallInvoker dispatcher)` |
| `ios/ForestModuleProvider.*` | iOS module provider (wired by `codegenConfig.ios.modulesProvider`) |
| `react-native.config.js` | Android autolinking of `cpp/CMakeLists.txt` as a pure C++ module |
| `test/cpp/` | Core tests vs. Python reference fixtures, and `bench.cpp` |
| `test/jsi/` | Hermes host (`jsi_host.cpp`) running `jsi_test.js` and `example_test.js` |
| `test/fixtures/` | **Generated** models + `*.expected.json` from `scripts/generate_fixtures.py` |
| `example/` | RN 0.89 example app; consumes the library from `../src` / `../cpp` |
| `docs/` | Markdown docs site, built by `scripts/build-docs.mjs` |

## Commands

```sh
npm run test:cpp     # C++ core vs fixtures (needs only cmake + a C++ compiler; ~10s)
npm run test:jsi     # needs npm install, ninja, CMake >= 3.21; builds Hermes into .hermes/ on first run (slow)
npm test             # both
npm run typecheck    # tsc --noEmit
npm run build        # lib/module, lib/commonjs, lib/typescript
npm run bench -- path/to/model.json 10000
npm run docs:build   # build/docs/index.html; fails on broken internal links
python scripts/generate_fixtures.py   # needs pip install xgboost lightgbm numpy; rewrites test/fixtures/ entirely
python scripts/compare_onnx.py        # fixtures vs ONNX Runtime (also needs onnx onnxmltools onnxruntime); source of docs/compared-with-onnx.md

# Sanitizers (CI runs this)
cmake -S test/cpp -B build/asan -DCMAKE_BUILD_TYPE=Debug -DFOREST_SANITIZE=ON && cmake --build build/asan -j && ./build/asan/forest_test test/fixtures
```

## Rules that are easy to break

- **Parity is the product.** Any change to loading or traversal must keep `npm run test:cpp` green. Tolerances are tight (XGBoost rtol 2e-5, LightGBM 1e-9), and threaded, row-by-row, strided, pointer-layout and dense-layout results must be **bit-identical** to the batch result.
- **Two traversal layouts.** Every traversal change goes in both the dense (heap) layout and the pointer layout in `cpp/ForestModel.cpp`, and in both `DenseNode` (f64) and `DenseNodeF32` (XGBoost) variants.
- **Keep the core C++17.** `test/cpp` builds `JsonValue/ForestModel/ModelLoader` as C++17; the app builds use C++20. Only `ForestJsi.cpp` and `NativeForestModule.cpp` may use C++20.
- **New `.cpp` files** must be added to `cpp/CMakeLists.txt` (Android), `test/cpp/CMakeLists.txt` (both targets) and `test/jsi/CMakeLists.txt`. The podspec and `Package.swift` pick them up by directory. iOS compiler settings are duplicated in both, so change them together.
- **Native API changes touch five places:** `cpp/ForestJsi.cpp` (including `getPropertyNames`), `src/types.ts` (`NativeForestModel` / `NativeForest`), `src/ForestModel.ts` or `src/index.ts`, `test/jsi/jsi_test.js`, and `docs/api-reference.md`.
- **Version is duplicated:** `package.json` `version` and `kVersion` in `cpp/ForestJsi.cpp`. Bump both. Releases stage on npm from a pushed `v*` tag (`.github/workflows/release.yml`), which fails if the tag doesn't match both; a maintainer then runs `npm stage approve` with 2FA.
- **Don't hand-edit generated files:** `test/fixtures/*` (regenerated wholesale by the script) and `example/src/models/*.ts` (from `example/scripts/train_models.py`).
- **Errors:** C++ throws `std::runtime_error`; the JSI layer prefixes messages with `[react-native-forest] `. Keep that prefix in user-facing TS errors too.
- **Format:** `.clang-format` (Google, 120 cols). TS is `strict` with `noUnusedLocals`/`noUnusedParameters`.

## Steering files

Read the relevant one before working in that area:

- [`.claude/steering/architecture.md`](.claude/steering/architecture.md): end-to-end call flow, the RN integration on each platform, and the data model.
- [`.claude/steering/cpp-core.md`](.claude/steering/cpp-core.md): `forest::Model` invariants, the parity semantics per library, performance layouts, and how to add a model feature or objective.
- [`.claude/steering/jsi-bindings.md`](.claude/steering/jsi-bindings.md): host objects, input handling, the async/threading model, and the TS wrapper contract.
- [`.claude/steering/testing-and-ci.md`](.claude/steering/testing-and-ci.md): test harnesses, fixtures, tolerances, CI jobs, and local setup gotchas.
- [`.claude/steering/example-and-docs.md`](.claude/steering/example-and-docs.md): example app wiring and the docs site build.
- [`.claude/steering/docs-and-claims.md`](.claude/steering/docs-and-claims.md): verifying claims, where every measured number comes from and which files repeat it, and how to write comparisons with other runtimes. Read it before editing `README.md` or `docs/`.
- [`.claude/steering/upstream-formats.md`](.claude/steering/upstream-formats.md): what changed across XGBoost and LightGBM releases, and the playbook for when the `fixtures` CI job fails.
- [`.claude/steering/debugging-parity.md`](.claude/steering/debugging-parity.md): how to find the cause when a prediction doesn't match Python.
- [`.claude/steering/untrusted-input.md`](.claude/steering/untrusted-input.md): treating model files and JS arguments as hostile, the rules for new loader code, and known gaps.
- [`.claude/steering/roadmap.md`](.claude/steering/roadmap.md): scope (nothing is out of scope) and the phased plan to support every model, output and platform.

Before saying a change is done, run the `verify` skill (`.claude/skills/verify/`). It picks the checks from the files you changed.

User-facing docs in `docs/` (especially `how-it-works.md`, `performance.md`, `contributing.md`) are accurate and more detailed. Update them when behavior changes.

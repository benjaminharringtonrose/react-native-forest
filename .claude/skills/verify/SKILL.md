---
name: verify
description: Run the react-native-forest checks that match the files changed on this branch (C++ parity tests, sanitizers, typecheck, Hermes JSI tests, example typecheck, docs build) and the repo's cross-file consistency rules. Use before saying a change is done, before committing or opening a PR, or when asked to "verify", "check" or "run the tests".
---

# Verify a change

## 1. Find what changed

```sh
git diff --name-only main...HEAD; git diff --name-only HEAD; git ls-files --others --exclude-standard
```

Use the union of the three lists. If `main` is missing locally, use `origin/main`.

## 2. Run the checks those files need

Run from the repo root. Run each command that applies, in this order, and stop at the first
failure to fix it.

| Changed | Run |
|---|---|
| `cpp/JsonValue.*`, `cpp/ForestModel.*`, `cpp/ModelLoader.cpp`, `test/cpp/`, `test/fixtures/`, `scripts/generate_fixtures.py` | `npm run test:cpp`, then the sanitizer build: `cmake -S test/cpp -B build/asan -DCMAKE_BUILD_TYPE=Debug -DFOREST_SANITIZE=ON && cmake --build build/asan -j && ./build/asan/forest_test test/fixtures` |
| `cpp/ForestJsi.*`, `src/`, `test/jsi/`, `example/src/demo.ts`, `example/src/models/` | `npm run typecheck`, then `npm run test:jsi`. The first run builds Hermes into `.hermes/` and takes several minutes; that is expected, so let it finish |
| Any C++ core file above | Also `npm run test:jsi`, since the JSI tests link the core |
| `example/` (other than generated files) | `(cd example && npm run typecheck)` |
| `docs/`, `scripts/build-docs.mjs` | `npm run docs:build` |
| `cpp/CMakeLists.txt`, `react-native.config.js`, `react-native-forest.podspec`, `Package.swift`, `ios/` | Can't be fully checked locally. Run what applies above, then say that the CI jobs `example`, `example-android` and `example-ios` are what check this |

`test:jsi` needs `npm install`, `ninja` and CMake 3.21 or newer. If a tool is missing, say which
check was skipped and why. Don't report it as passing.

## 3. Check the cross-file rules

These come from CLAUDE.md. Check each one that applies to the diff:

- **Version**: if `package.json` `version` or `kVersion` in `cpp/ForestJsi.cpp` changed, both must match.
- **Native API**: a new or changed property or function on `__forest` or the model host object
  must appear in all of: `cpp/ForestJsi.cpp` (including `getPropertyNames`), `src/types.ts`,
  `src/ForestModel.ts` or `src/index.ts`, `test/jsi/jsi_test.js`, and `docs/api-reference.md`.
- **New `.cpp` file**: listed in `cpp/CMakeLists.txt`, `test/cpp/CMakeLists.txt` (both targets)
  and `test/jsi/CMakeLists.txt`.
- **Traversal change** in `cpp/ForestModel.cpp`: made in both the dense and the pointer layout,
  and for both `DenseNode` and `DenseNodeF32`.
- **C++17**: no C++20 features in `JsonValue`, `ForestModel` or `ModelLoader` (`test:cpp`
  catches most of these).
- **Generated files**: `test/fixtures/*` changed only by rerunning `scripts/generate_fixtures.py`,
  and `example/src/models/*.ts` only by rerunning `example/scripts/train_models.py`.
- **Docs**: if behavior, speed, fixtures or the version changed, follow
  `.claude/steering/docs-and-claims.md`, and list any measured numbers that are now stale.
- **Format**: run `clang-format --dry-run --Werror` on changed C++ files, if `clang-format` is installed.

## 4. Report

List every command you ran, with pass or fail. For a failure, include the relevant lines of
output. List the checks you skipped and why, and any rule from step 3 that the diff breaks. Say
"verified" only if every check that applies ran and passed.

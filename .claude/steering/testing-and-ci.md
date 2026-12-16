# Testing and CI

## Local prerequisites

- `npm run test:cpp` / `npm run bench`: `cmake` and a C++17 compiler only. No `npm install`
  needed. Runs in about 10s and builds into `build/test/`.
- `npm run test:jsi`: `npm install` (for `node_modules/react-native/sdks/.hermesv1version`
  and `tsc`), `ninja`, `git`, and CMake ≥ 3.21 (Hermes requires it; the repo's own CMakeLists need only 3.13). On first run it clones and builds Hermes into `.hermes/` (several
  minutes, cached after that). Override with `HERMES_DIR` / `HERMES_TAG`; add sanitizers with
  `FOREST_SANITIZE=ON`. It runs `npm run build` itself, because it tests `lib/commonjs`.
- Fixture regeneration: `pip install xgboost lightgbm numpy`.

## `test/cpp/forest_test.cpp`

For every `test/fixtures/*.expected.json` (`name`, `model`, `format`, `input`, `predict`, `raw`,
`leaf`, optional `iterations`), it checks:

- predict, raw and leaf vs the reference. Tolerances: XGBoost `rtol 2e-5, atol 2e-6`; LightGBM
  `rtol 1e-9, atol 1e-12`; leaves are exact.
- float32 input (XGBoost only against the reference).
- **Exact (0 tolerance) equality with the batch result** for: `numThreads=4`, row-by-row,
  wider stride, and recompiled pointer-only (`compile(0)`) and dense-only (`compile(64)`)
  layouts. The dense and pointer layouts are checked against the reference.
- Error cases: empty, garbage, truncated JSON/UBJ, cyclic LightGBM tree, and CRLF line endings loading OK.
- It prints a micro benchmark at the end.

The test uses a custom `CHECK` macro, not a framework. Add new assertions in the same style.

## `test/jsi`

`jsi_host.cpp` provides the globals `print`, `readText`, `readBytes`, `FIXTURES`, `LIB`,
`evalModule(path, require)`, and `performance.now`. Scripts signal completion by setting
`globalThis.__testsDone = true` and report failures through `__testFailures`. The event loop
times out after 60s.

- `jsi_test.js`: raw `__forest` bindings and the compiled `lib/commonjs` wrapper. It covers input forms,
  async APIs, dispose during prediction, and error messages.
- `example_test.js`: compiles `example/src/demo.ts` with `test/jsi/tsconfig.example.json` into
  `build/example-js` and runs the example's logic, including its parity check.

## Fixtures

`scripts/generate_fixtures.py` **deletes everything in `test/fixtures/`** and retrains 51 cases
(seeded, single-threaded). `legacy_variant()` rewrites 3.x JSON into the 1.x layout (scalar
`base_score`, `dart` wrapper, bool `default_left`). CI's `fixtures` job retrains with the
*latest* xgboost/lightgbm, so upstream format changes surface there even though committed
fixtures pass.

### Adding a fixture

- **Append new cases at the end of `main()`**, after the `# Added later` comment. Every case draws
  from one shared seeded generator (`default_rng(42)`) in call order. Inserting or reordering a case
  changes the training data of every case after it, and the diff covers the whole directory.
- `xgb_case(name, kind, params, rounds=12, missing=0.0, cat_cols=(), ext="json", groups=False, limit=None)`
  and `lgb_case(..., zeros=0.0, groups=False, limit=None)`:
  - `kind` picks the labels: `reg`, `bin`, `multi` (3 classes), `count`, `pos`, `rank` (needs
    `groups=True`) or `prob`.
  - `missing` / `zeros` are the fractions of NaN / 0.0 cells. `cat_cols` marks categorical columns
    (values 0–6).
  - `ext="ubj"` saves XGBoost as UBJSON. `limit` predicts with `iteration_range` / `num_iteration`
    and records `iterations` in the expected JSON.
  - `params` override the defaults: XGBoost `max_depth 4, eta 0.3`; LightGBM
    `num_leaves 15, learning_rate 0.2, deterministic`. Both are single-threaded and seeded.
- `legacy_variant(src, dst)` rewrites an existing 3.x JSON fixture into the 1.7.6 layout and
  reuses `src`'s expected outputs. Use it only for differences in file layout, never for behavior
  that changed between XGBoost versions.
- Reference outputs come from the xgboost / lightgbm installed locally. Put their versions in the
  commit message.
- Fixture counts are repeated in the docs (27 XGBoost / 24 LightGBM in
  `docs/compared-with-onnx.md`, "~50" in prose, 51 above). Update them; see
  [docs-and-claims.md](docs-and-claims.md).

## CI (`.github/workflows/ci.yml`, `docs.yml`, `release.yml`)

| Job | Runs |
|---|---|
| `core` | `npm ci`, typecheck, build, `test:cpp` (Release), then ASan+UBSan build of `forest_test` |
| `jsi` | Hermes (cached by tag) + `scripts/test-jsi.sh` |
| `example` | example typecheck, Metro bundles (android + ios), asserts autolinking sees a pure C++ dep with `cxxModuleHeaderName: NativeForestModule`, asserts iOS codegen maps `Forest` → `ForestModuleProvider` |
| `example-android` | `./gradlew :app:assembleDebug` (arm64-v8a) and greps `__forest` in `libappmodules.so` |
| `example-ios` | macOS: `react-native spm sync` (asserts `Self-managed: ReactNativeForest`), then `xcodebuild` for the simulator without signing |
| `fixtures` | regenerate fixtures with current Python packages, then `test:cpp` |
| `docs` | builds the site on PRs touching docs; deploys to GitHub Pages on `main` |
| `release` | on `v*` tags: tag must equal `package.json` version and `kVersion`, then typecheck, `test:cpp`, `npm stage publish --provenance` with npm 12 (secret `NPM_ACCESS_TOKEN` is a staging-only token; `-` tags go to dist-tag `next`), GitHub release. The version is public only after a maintainer runs `npm stage approve <stage-id>` with 2FA |

Before finishing a C++ change, run at least `npm run test:cpp` plus the sanitizer build.
For JSI or TS changes, also run `npm run typecheck` and `npm run test:jsi`.

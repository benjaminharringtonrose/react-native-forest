---
title: Testing and contributing
group: Internals
---

# Testing and contributing

## Repository layout

| Path | Contents |
|---|---|
| `cpp/` | The runtime: parser, loaders, compiled model, JSI bindings, TurboModule |
| `ios/` | `ForestModuleProvider`, the iOS module provider |
| `src/` | TypeScript API |
| `test/cpp/` | C++ tests against Python reference outputs, and the benchmark |
| `test/jsi/` | A Hermes host that runs the JSI bindings and the TS wrapper |
| `test/fixtures/` | Models and reference outputs produced by `scripts/generate_fixtures.py` |
| `example/` | The example app |
| `docs/` | This site |

## Running the tests

```sh
pip install xgboost lightgbm numpy
python scripts/generate_fixtures.py   # train ~50 small models and record reference outputs
npm run test:cpp                      # C++ core against the reference outputs
npm run test:jsi                      # JSI bindings and the TS wrapper inside Hermes
```

- **`test:cpp`** checks predictions, raw margins and leaf indices for every fixture. It covers float32 and float64 input, both tree layouts, single rows and batches, threading and strided input, and the error paths. CI also runs it under AddressSanitizer and UndefinedBehaviorSanitizer.
- **`test:jsi`** builds Hermes from source, at the release React Native uses, the first time it runs (this takes a few minutes), then caches it in `.hermes/`. It needs CMake 3.21 or newer and Ninja. It then covers:
  - every input form and both async APIs
  - disposal during a prediction, and the error messages
  - the compiled TypeScript wrapper
  - the example app's `demo.ts`

## Fixtures

`scripts/generate_fixtures.py` trains a deliberately wide spread of small models: most objectives, DART, random forests, categorical features, missing values, zero-as-missing and deep LightGBM trees. It saves each one in every format, together with Python's predictions. CI regenerates them with the latest XGBoost and LightGBM releases, so a format change upstream shows up as a failing test.

## Continuous integration

| Job | What it does |
|---|---|
| `core` | C++ tests in Release and with sanitizers |
| `jsi` | Hermes JSI tests |
| `fixtures` | Retrains fixtures with current Python packages and re-runs the C++ tests |
| `example` | Type check, Metro bundles for both platforms, autolinking and iOS codegen checks |
| `example-android` | Builds the example's debug APK, which compiles the C++ with the Android NDK |
| `example-ios` | Builds the example for the iOS simulator through Swift Package Manager |
| `docs` | Builds this site on pull requests, and deploys it to GitHub Pages on every push to `main` |
| `release` | On a `v*` tag: checks the version, runs the C++ tests, stages the package on npm and creates a GitHub release |

## Releasing

1. Set the new version in both `package.json` and `kVersion` in `cpp/ForestJsi.cpp`, and merge that to `main`.
2. Tag the merge commit and push the tag:

   ```sh
   git tag v0.2.0 && git push origin v0.2.0
   ```

3. Approve the staged version with your npm 2FA. Until then it isn't public:

   ```sh
   npm stage list react-native-forest
   npm stage approve <stage-id>
   ```

The `release` workflow fails if the tag doesn't match both versions. It uses npm's staged publishing (`npm stage publish`, npm 12 or newer) with provenance, authenticated by the `NPM_ACCESS_TOKEN` repository secret. That is a staging-only token, so CI can upload a release but never make one public by itself. A tag with a hyphen, such as `v0.2.0-rc.1`, goes to the `next` dist-tag and is marked as a pre-release.

## The docs

The pages are Markdown in `docs/`. To build the site:

```sh
npm run docs:build   # writes build/docs/index.html
```

The result is a single self-contained HTML file. The `docs` workflow builds it on every pull request that touches `docs/`, so broken links fail the check. Every merge to `main` that changes the docs publishes the site to GitHub Pages.

## Adding a model feature

1. Add a fixture that exercises it to `scripts/generate_fixtures.py`.
2. Teach `cpp/ModelLoader.cpp` to read it, and add any validation to `Model::validate()`.
3. If it changes traversal, handle it in both layouts in `cpp/ForestModel.cpp`, the dense layout and the pointer layout.
4. Run `npm test` and check the sanitizer build.

# Example app and docs site

## Example app (`example/`)

React Native 0.89 / React 19.3 app (Node ≥ 22.11). It has its own `package.json`, lockfile and
`node_modules`, so install in both the root and `example/`.

- **Library wiring**: `example/react-native.config.js` autolinks the repo root as
  `react-native-forest`. `example/metro.config.js` maps the package to the root (`../src` via the
  `react-native` field), watches the root, and **blocks** the root's `node_modules`, `lib`, `build`
  and `.hermes`, so there's exactly one copy of react/react-native.
- JS edits in `../src` hot-reload. Edits in `../cpp` need a native rebuild (`npm run ios` / `npm run android`).
- iOS uses **Swift Package Manager** (no Podfile, no Ruby). `npm install` runs
  `scripts/setup-ios.js` → `npx react-native spm` on macOS, which generates the gitignored
  `ios/build/` package roots (xcframeworks, autolinking). Without them Xcode can't resolve packages.
  `npm run ios` syncs before each build. Build from `ios/ForestExample.xcodeproj` (there's no workspace).
  `ios/build/generated/autolinking/libs/ReactNativeForest` is a symlink back to the repo root, so any
  tool that walks `example/` must ignore `ios/build` (tsconfig `exclude` and `.eslintrc.js` already do).
  Android: no extra setup.
- `ios/ReactNativeSPM/` (scripts, xcconfig) and `ios/ForestExample.xcodeproj/.spm-injected.json`
  are written by `react-native spm` and overwritten on every `spm add` / `spm update`. They're
  committed, but don't edit them or "clean them up".
- `src/demo.ts` holds all library usage, with no UI code. `example_test.js` runs it in Hermes, so
  keep it free of React Native imports beyond `react-native-forest`. `App.tsx` + `src/components/ui.tsx` are the UI.
- `src/models/creditRiskModel.ts` (XGBoost, 150 trees, 7 named features), `irisModel.ts`
  (LightGBM multiclass) and `reference.ts` (Python predictions for the parity card) are
  **generated** by `example/scripts/train_models.py` (`npm run train`; needs scikit-learn too).
  Don't edit them by hand.

## Docs site (`docs/`)

- Each page is `docs/<id>.md` with required front matter `title:` and `group:`. The build throws
  without them.
- Sidebar order is the `ORDER` array in `scripts/build-docs.mjs`. Add new pages there.
- `npm run docs:build` writes one self-contained `build/docs/index.html` with hash routing
  (`#page` / `#page--heading`). Broken internal links fail the build.
- Assets: `docs/site/app.js`, `docs/site/style.css`. Highlighting via highlight.js (ts, tsx, js,
  python, sh, json registered; register others in the script if you use them).
- Published to GitHub Pages by `.github/workflows/docs.yml` on pushes to `main`.

When you change behavior, update the matching page (`api-reference`, `supported-models`,
`how-it-works`, `performance`, `troubleshooting`) and the README tables. For what the docs may
claim, and where each measured number comes from, see [docs-and-claims.md](docs-and-claims.md).

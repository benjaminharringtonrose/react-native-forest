# react-native-forest example

A React Native 0.89 app that runs two gradient-boosted tree models on device:

| Card | Model | Shows |
| --- | --- | --- |
| **Credit risk** | XGBoost `binary:logistic`, 150 trees, 7 named features | Live scoring on every tap (`predictOne` with a record), missing values (`null` employment history) |
| **Iris species** | LightGBM `multiclass`, 3 classes | Per-class probabilities |
| **Parity check** | both | Re-predicts 50 rows scored by the Python libraries at training time and shows the largest difference |
| **Benchmark** | credit model | 100,000 rows with `predictAsync` (off the JS thread), then single-row latency |

All library usage is in [`src/demo.ts`](src/demo.ts). [`App.tsx`](App.tsx) is the UI.

## Run it

```sh
# from the repository root
npm install
cd example
npm install

npm run pods      # iOS only: bundle install && pod install
npm run ios       # or: npm run android
```

The app uses the library straight from the repository (`../src` for JS, `../cpp` and `../ios` for native code):

- [`react-native.config.js`](react-native.config.js) autolinks the repository root as `react-native-forest`.
- [`metro.config.js`](metro.config.js) resolves the package to the root and keeps a single copy of `react` / `react-native`.

Edits to `../src` hot-reload. Edits to `../cpp` need a native rebuild.

## Models

The models live in [`src/models/`](src/models) as TypeScript modules that export the model file as a string, so they need no asset or file-system setup. `scripts/train_models.py` regenerates them, together with the reference predictions used by the parity check:

```sh
pip install xgboost lightgbm scikit-learn numpy
npm run train
```

The credit-risk data is synthetic. Iris is scikit-learn's bundled dataset.

In a real app you would usually download models at runtime and load them with `loadModelFromFileAsync(path)`. Then the model never passes through JS memory, and you can update it without shipping a new app release.

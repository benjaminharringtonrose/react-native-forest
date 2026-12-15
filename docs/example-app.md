---
title: Example app
group: Getting started
---

# Example app

The repository's [`example/`](https://github.com/benjaminharringtonrose/react-native-forest/tree/main/example) folder is a React Native 0.89 app that runs two real models on the device.

| Card | Model | Shows |
|---|---|---|
| **Credit risk** | XGBoost `binary:logistic`, 150 trees, 7 named features | Live scoring on every tap with `predictOne` on a record, and missing values (unknown employment history) |
| **Iris species** | LightGBM `multiclass`, 3 classes | One probability per class, with presets |
| **Parity check** | both | 50 rows scored by the Python libraries at training time, re-scored on the device, with the largest difference shown |
| **Benchmark** | credit model | 100,000 rows with `predictAsync`, then single-row latency |

## Run it

```sh
# from the repository root
npm install
cd example
npm install

npm run ios        # or: npm run android
```

The iOS project uses Swift Package Manager, so there is no CocoaPods step. On macOS, `npm install` sets up the Swift packages (it runs `npx react-native spm`), and `npm run ios` keeps them in sync. To build from Xcode, open `ios/ForestExample.xcodeproj`.

The app uses the library straight from the repository. JS comes from `../src`, and native code from `../cpp` and `../ios`. Edits to the TypeScript hot-reload, and edits to the C++ need a native rebuild.

## How it uses the library

All library calls are in `example/src/demo.ts`. Loading both models off the JS thread:

```ts
export async function loadDemoModels(): Promise<Models> {
  const [creditRisk, iris] = await Promise.all([
    loadModelAsync(creditRiskModel),
    loadModelAsync(irisModel),
  ]);
  return { creditRisk, iris };
}
```

Scoring an application from a record, where `null` means unknown:

```ts
export function scoreApplication(model: ForestModel, app: CreditApplication) {
  const { value, micros } = timed(() => model.predictOne(app)[0]);
  return { probability: value, micros };
}
```

## Results

Run in Hermes against the real native bindings:

| Check | Result |
|---|---|
| XGBoost parity, 25 rows | max difference 1.7e-7 |
| LightGBM parity, 25 rows | max difference 0 |
| Batch of 20,000 rows | 0.9 µs/row |
| Single row (`predict` on a one-row `Float64Array`), including the JS call | about 2 µs |

These timings come from `npm run test:jsi` on an Apple M4. Expect larger numbers on a phone, and use the benchmark card to measure yours.

## Regenerating the models

```sh
pip install xgboost lightgbm scikit-learn numpy
npm run train      # in example/
```

`scripts/train_models.py` trains both models and writes them to `src/models/` as TypeScript modules, along with the Python predictions the parity check compares against. The credit data is synthetic, and iris is scikit-learn's bundled dataset.

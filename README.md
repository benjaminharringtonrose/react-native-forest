# react-native-forest

[![CI](https://github.com/benjaminharringtonrose/react-native-forest/actions/workflows/ci.yml/badge.svg)](https://github.com/benjaminharringtonrose/react-native-forest/actions/workflows/ci.yml) [![Docs](https://github.com/benjaminharringtonrose/react-native-forest/actions/workflows/docs.yml/badge.svg)](https://benjaminharringtonrose.github.io/react-native-forest/)

Run **XGBoost** and **LightGBM** models in React Native at native speed.

A lot of production ML is tabular: fraud scores, churn and propensity models, ranking, risk and pricing. These models are gradient-boosted trees. To score them in a React Native app, the usual options are to call a server, port the model to JavaScript, or convert it to ONNX and run it with ONNX Runtime. react-native-forest is another option: it loads the model files your data scientists already produce and evaluates them in C++ over JSI. There is no bridge, no serialization, no server round trip and no conversion step.

```ts
import { loadModel } from 'react-native-forest';

const model = loadModel(modelJson); // booster.save_model("model.json")
const [pFraud] = model.predictOne({ amount: 129.5, hour: 23, country_risk: 0.7 });
```

- **Parity** with `Booster.predict()`: the same probabilities, margins and leaf indices as the Python packages, including missing values, categorical splits, DART and random forests. LightGBM results are identical to float64 rounding, and XGBoost results to float32 precision, which is what XGBoost computes in. This is checked in CI against freshly trained models (see [Testing](#testing)).
- **Fast**: faster than XGBoost's and LightGBM's own C++ predictors on a single thread (about 1.2× and 1.6× on an Apple M4), and more than 10× faster than calling XGBoost from Python one row at a time (see [Performance](#performance)). Typed-array input is read in place with no copy.
- **Small and self-contained**: about 2,800 lines of C++ with no dependencies. It includes its own JSON/UBJSON parser and doesn't link libxgboost or liblightgbm.
- **Async when you need it**: `loadModelAsync` and `predictAsync` run on a background thread and keep the JS thread free.

**Documentation: [benjaminharringtonrose.github.io/react-native-forest](https://benjaminharringtonrose.github.io/react-native-forest/)**. The source is in [`docs/`](docs).

See [`example/`](example) for a complete app: live credit scoring with XGBoost, iris classification with LightGBM, an on-device parity check against the Python libraries, and a benchmark.

## Requirements

- React Native **0.87 or newer** with the New Architecture (the default). The example app and CI use 0.89.
- iOS and Android. Web is not supported.

## Installation

```sh
npm install react-native-forest
npx react-native run-ios   # or run-android
```

There is no other setup. On iOS the package supports both Swift Package Manager and CocoaPods, and `run-ios` links it either way: it syncs the Swift packages, or runs `pod install` for you. On Android, autolinking adds the C++ sources to your app's native build, with no Java, Kotlin or Gradle setup. See [Installation](https://benjaminharringtonrose.github.io/react-native-forest/#installation) for details.

## Exporting a model

| Library  | Export                                   | Load as                                      |
| -------- | ---------------------------------------- | -------------------------------------------- |
| XGBoost  | `booster.save_model("model.json")`       | text (`string`)                              |
| XGBoost  | `booster.save_model("model.ubj")`        | bytes (`ArrayBuffer` / `Uint8Array`), smaller and faster to parse |
| LightGBM | `booster.save_model("model.txt")`        | text (`string`)                              |

For scikit-learn wrappers, use `clf.get_booster().save_model(...)` (XGBoost) or `clf.booster_.save_model(...)` (LightGBM). XGBoost models from 1.x through 3.x are supported. The format is detected from the content.

## Usage

### Loading

```ts
import { loadModel, loadModelAsync, loadModelFromFile, loadModelFromFileAsync } from 'react-native-forest';

// From text or bytes you already have in JS (bundled, fetched, ...)
const model = loadModel(text);
const model = await loadModelAsync(arrayBuffer); // parsed off the JS thread

// From a file on the device: read natively, never copied into JS
const model = await loadModelFromFileAsync(`${documentsDir}/churn.ubj`);
```

To bundle a model with the app, ship it as an asset and read it with your file-system library of choice, or download it at runtime. Downloading lets you update models without an app release.

### Predicting

```ts
// One row: an array in feature order, or a record keyed by feature name
model.predictOne([0.3, null, 12, 1]);            // => [0.82]
model.predictOne({ age: 31, income: null });     // missing keys and null are "missing"

// A batch: a row-major Float32Array/Float64Array, read in place with no copy
const X = new Float32Array(rows * model.numFeatures);
const p = model.predict(X);                      // Float64Array, rows * outputs

// Or arrays of rows
model.predictRows([[...], [...]]);               // number[][]

// Large batches without blocking the JS thread
const p = await model.predictAsync(X);
```

Outputs per row:

| Model                                          | `predict` returns per row                |
| ---------------------------------------------- | ---------------------------------------- |
| regression, ranking                            | 1 value                                  |
| binary classification                          | 1 probability                            |
| multiclass (`multi:softprob`, `multiclass`, `multiclassova`) | one probability per class  |
| `multi:softmax`                                | 1 value: the predicted class index       |

Missing values: pass `NaN`, `null` or `undefined`. They follow the learned default direction, exactly as in training. If you trained with a sentinel such as `DMatrix(missing=-999)`, map it to `NaN` before predicting.

Categorical features: pass the integer category codes the model was trained on, such as pandas `.cat.codes`.

### Options

```ts
model.predict(X, {
  rawScore: true,        // margins (output_margin=True / raw_score=True)
  iterationBegin: 0,     // rounds [begin, end): iteration_range=(begin, end) in XGBoost,
  iterationEnd: 100,     // start_iteration=begin, num_iteration=end - begin in LightGBM
  numThreads: 0,         // 0 = automatic (large batches only), 1 = calling thread, n = up to n threads
});

model.predictLeaf(X);    // leaf index per tree (pred_leaf=True), e.g. for embeddings
```

### Model info

```ts
model.format;        // 'xgboost' | 'lightgbm'
model.objective;     // 'binary:logistic', 'multiclass', ...
model.numFeatures;
model.numOutputs;    // classes, or targets / quantiles for multi-output XGBoost models; else 1
model.numTrees;
model.numIterations;
model.featureNames;  // as stored in the model
model.memoryUsage;   // bytes of native memory
model.dispose();     // free native memory now instead of at GC
```

## What's supported

| | XGBoost | LightGBM |
|---|---|---|
| Formats | JSON, UBJSON (1.x–3.x layouts) | text model |
| Boosters | `gbtree`, `dart`, random forests (`num_parallel_tree`) | `gbdt`, `dart`, `goss`, `rf` |
| Objectives | `reg:*`, `binary:logistic/logitraw/hinge`, `multi:softprob/softmax`, `count:poisson`, `reg:gamma`, `reg:tweedie`, `survival:cox/aft`, `rank:*` | `regression*` (incl. `reg_sqrt`), `binary`, `multiclass`, `multiclassova`, `poisson`, `gamma`, `tweedie`, `cross_entropy`, `cross_entropy_lambda`, `lambdarank`, `rank_xendcg`, `huber`, `fair`, `quantile`, `mape` |
| Missing values | NaN → learned default | NaN / zero-as-missing / none, as trained |
| Categorical splits | yes | yes |
| Iteration ranges, raw scores, leaf indices | yes | yes |

Not supported (loading fails with a clear error): `gblinear`, XGBoost multi-output trees (`multi_strategy="multi_output_tree"`), LightGBM linear trees (`linear_tree=True`) and LightGBM `dump_model()` JSON. SHAP contributions are not implemented yet.

## Performance

Single-threaded, 500 trees, 30 features, 10,000 rows. Measured on an Apple M4 (macOS) against the Python packages' own predictors:

| Model | react-native-forest | Reference library |
| --- | --- | --- |
| XGBoost, depth 6 | 2.25 µs/row (3.8 µs for a single row) | XGBoost 3.4 `inplace_predict`: 2.75 µs/row (45 µs for a single row from Python) |
| LightGBM, 63 leaves | 20.4 µs/row (10.7 µs for a single row) | LightGBM 4.7 `predict`: 32–36 µs/row (26 µs for a single row from Python) |

Run `npm run bench -- path/to/model.json 10000` to measure your own model. Ratios depend on the CPU, and phones are slower in absolute terms.

How it gets there:

- Trees up to depth 8 are compiled into a dense heap layout, the same idea as XGBoost's array layout. The next node is computed (`2i + 1 + dir`) rather than loaded, and each step is branch-free.
- XGBoost trees use 8-byte nodes (a float32 threshold and a feature index), half the size of a general node, so twice as many trees fit in cache. Float64 input is converted to float32 once per block of rows rather than at every comparison. Results are unchanged, because XGBoost compares in float32 anyway.
- Batches are processed in row blocks: every tree is walked by a block of rows while it sits in cache. Eight rows go through a tree in lockstep, so the CPU overlaps their independent paths.
- Single rows interleave eight trees instead, since there is only one row to work on.
- Deep, unbalanced trees (typical LightGBM leaf-wise models) use a compact pointer layout, with short paths finishing early.
- Missing, zero-as-missing and categorical handling sits on an out-of-line slow path, so ordinary splits pay nothing for it.

## Compared with ONNX Runtime

[ONNX Runtime](https://onnxruntime.ai) (`onnxruntime-react-native`) can also run these models after converting them with `onnxmltools`. Measured on the same models and the same machine:

| | react-native-forest | ONNX Runtime |
| --- | --- | --- |
| Model types | XGBoost and LightGBM only | Neural networks, scikit-learn, tree ensembles and more |
| Model input | The saved XGBoost or LightGBM file | A converted `.onnx` file |
| XGBoost results | Match Python on all test fixtures | Match on 21 of 27; cox, logitraw, ranking and multi-quantile objectives convert to wrong output |
| LightGBM results | Match Python exactly | Within about 1e-6 (thresholds and leaf values stored as float32) |
| XGBoost speed (batch / one row) | 2.15 µs/row / 3.5 µs | 7.2 µs/row / 13.5 µs |
| LightGBM speed (batch / one row) | 10.4 µs/row / 9.2 µs | 7.1 µs/row / 12.7 µs |
| Native code (arm64) | about 0.2 MB | about 25.8 MB (Android) |
| Hardware acceleration | No | CoreML and NNAPI execution providers |
| Maturity | New (0.1.0) | Widely used, maintained by Microsoft |

The fixtures were written to test react-native-forest, so they cover what it supports. The full methodology, the limits of this comparison and a script to reproduce it are in [Compared with ONNX Runtime](https://benjaminharringtonrose.github.io/react-native-forest/#compared-with-onnx).

## How it works

```
JS (src/)  ──►  globalThis.__forest  (JSI host functions, cpp/ForestJsi.cpp)
                      │
                      ▼
            forest::Model (cpp/ForestModel.*): compiled trees, predict
                      ▲
   cpp/ModelLoader.cpp: XGBoost JSON/UBJSON + LightGBM text → Model
```

`NativeForestModule` is a pure C++ TurboModule with a single method, `install()`, which defines `globalThis.__forest`. After that, every call goes straight through JSI: models are `jsi::HostObject`s, and typed arrays are read through their `ArrayBuffer` without copying. Async work runs on a background thread and settles its promise through React Native's `CallInvoker`. Each loaded model is immutable, so concurrent predictions are safe.

## Testing

```sh
pip install xgboost lightgbm numpy
python scripts/generate_fixtures.py   # train ~50 small models, record reference outputs
npm run test:cpp                      # C++ core vs. reference: predictions, margins, leaves
npm run test:jsi                      # JSI bindings, TS wrapper and the example app's logic inside a real Hermes runtime
```

- `test/cpp` checks every fixture's predictions, raw margins and leaf indices against the Python libraries. It also checks float32 and float64 input, both tree layouts, single-row versus batch, threads and strides, and the error handling. CI also runs it under AddressSanitizer and UBSan.
- `test/jsi` builds Hermes from source (the release your React Native version uses) and runs the real bindings. That covers every input form, both async APIs, disposal while a prediction is in flight, error messages, and the compiled TypeScript wrapper.

## License

MIT

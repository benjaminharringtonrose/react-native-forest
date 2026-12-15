---
title: Compared with ONNX Runtime
group: Internals
---

# Compared with ONNX Runtime

[ONNX Runtime](https://onnxruntime.ai) can also run gradient-boosted trees in a React Native app, through `onnxruntime-react-native`. It is a general-purpose engine: the same runtime runs neural networks, scikit-learn pipelines and tree ensembles. react-native-forest does one thing. It loads XGBoost and LightGBM model files as they are and evaluates them directly.

This page compares the two on accuracy, speed, size and setup. All numbers come from the measurements below. They aren't estimates, and the comparison can be re-run with `scripts/compare_onnx.py`.

## Summary

| | react-native-forest | ONNX Runtime |
|---|---|---|
| Model input | The XGBoost or LightGBM file itself | An `.onnx` file converted with `onnxmltools` |
| XGBoost accuracy | Matches `Booster.predict()` on every fixture | Matches on 21 of 27 fixtures; 5 objectives give wrong output |
| LightGBM accuracy | Matches to the last bit (one objective is 1 ulp off) | Within about 1e-6, never exact |
| Speed, XGBoost | 2.15 µs/row batch, 3.5 µs single row | 7.2 µs/row batch, 13.5 µs single row |
| Speed, LightGBM | 10.4 µs/row batch, 9.2 µs single row | **7.1 µs/row batch**, 12.7 µs single row |
| Native code size (arm64) | about 0.2 MB | about 25.8 MB (`libonnxruntime.so`, Android) |
| iOS integration | Swift Package Manager or CocoaPods, autolinked | CocoaPods (`onnxruntime-c` pod) |
| Other model types | No | Yes: neural networks, scikit-learn, CatBoost and more |

If the app only runs XGBoost or LightGBM models, react-native-forest gives exact results with no conversion step, from far less native code. If it also runs neural networks or other model types, ONNX Runtime covers them all with one runtime. ONNX Runtime is also faster for large LightGBM batches.

## Accuracy

Every fixture in `test/fixtures/` was converted to ONNX and run in ONNX Runtime. The outputs were compared with the Python reference predictions, under the same tolerances react-native-forest is tested with (XGBoost: rtol 2e-5, atol 2e-6; LightGBM: rtol 1e-9, atol 1e-12).

Versions: onnxmltools 1.17.0, onnx 1.23.2, ONNX Runtime 1.32.0, XGBoost 3.4.1 and LightGBM 4.7.0. Each XGBoost model was converted both as a raw `Booster` and through the matching scikit-learn wrapper (`XGBClassifier`, `XGBRegressor` or `XGBRanker`), with float32 and float64 input, and the best result was kept.

### XGBoost

21 of 27 fixtures match XGBoost within tolerance. Like react-native-forest, ONNX Runtime compares in float32 here, as XGBoost does.

These six don't:

| Fixture | What happens |
|---|---|
| `survival:cox` | Converts without error. The output is the raw margin instead of `exp(margin)`, off by up to 2,489. |
| `binary:logitraw` | As a `Booster`, it's treated as `binary:logistic`, so the output is a probability instead of a margin. `XGBClassifier` raises `Unexpected objective`. |
| `rank:pairwise`, `rank:ndcg` | As a `Booster`, they're treated as `binary:logistic`, with no error. `XGBRanker` isn't supported by the converter. |
| `reg:quantileerror` with 3 quantiles | Converts without error. All trees are summed into the first output and the other two outputs are 0. |
| `iteration_range` | ONNX has no option to use only some of the trees at inference. You would have to export a truncated model for each range. |

`binary:hinge` works only through `XGBClassifier`. As a raw `Booster`, the converter treats it as regression and returns margins.

When the converter can't recognize the objective of a raw `Booster`, it guesses `binary:logistic`. That is why several of these failures produce no error, only wrong numbers.

### LightGBM

All 23 LightGBM fixtures that can be converted (every one except the iteration limit) are within 1e-6 of LightGBM's output, and none is off by more than 1e-3. None matches exactly: 56 to 60 of the 60 rows in each fixture fall outside the 1e-9 tolerance.

The cause is in the converted model. Even with float64 input, the ONNX graph stores split thresholds and leaf values as float32 (`nodes_values` and `target_weights` are `FLOATS` attributes). LightGBM itself uses float64, and so does react-native-forest, which is why its LightGBM output is bit-identical.

On a larger model (500 trees, 63 leaves, 10,000 rows), the largest difference was 2.8e-7 with float64 input and 2.2e-6 with float32 input. That is negligible for most apps. It still matters if you compare on-device scores with server scores exactly, or apply a hard cutoff to a score.

The converter can't produce a float64-input classifier (binary or multiclass), so those models run with float32 input.

## Speed

Single thread on an Apple M4, 500 trees, 30 features, 10,000 rows of float32 input, best of 5 runs. Both engines were measured from C++ with the same timing loop. ONNX Runtime used its C++ API, with one intra-op thread and all graph optimizations on.

| Model | react-native-forest batch | ONNX Runtime batch | react-native-forest single row | ONNX Runtime single row |
|---|---|---|---|---|
| XGBoost, depth 6 | **2.15 µs/row** | 7.2 µs/row | **3.5 µs** | 13.5 µs |
| LightGBM, 63 leaves | 10.4 µs/row | **7.1 µs/row** | **9.2 µs** | 12.7 µs |

For large LightGBM batches, ONNX Runtime is about 1.45× faster. Its nodes hold float32 thresholds, so they are smaller than react-native-forest's float64 LightGBM nodes. That is also why its LightGBM results aren't exact. For single rows, which is what most apps score, react-native-forest is faster for both libraries.

These numbers leave out JavaScript. In an app, react-native-forest's synchronous `predict()` calls straight into C++ through JSI. `onnxruntime-react-native` uses an async, promise-based API with tensors, which has its own per-call overhead. That overhead wasn't measured here.

## Size

- **react-native-forest:** the C++ core (`JsonValue`, `ForestModel`, `ModelLoader`) compiles to about 205 KB for iOS arm64 at `-O3`, which is how it ships. The JSI bindings add a little on top.
- **ONNX Runtime:** `onnxruntime-react-native` 1.24.3 uses the full ONNX Runtime build. On Android, `libonnxruntime.so` for arm64-v8a is 25.8 MB, uncompressed, in `onnxruntime-android` 1.24.3. On iOS it depends on the `onnxruntime-c` pod.

ONNX Runtime can be shrunk with a custom minimal build that includes only the operators your models use. That means building ONNX Runtime from source yourself.

## Setup

- **react-native-forest:** you ship the file `save_model()` wrote. The library is a pure C++ TurboModule. It autolinks on Android and on iOS, through Swift Package Manager or CocoaPods.
- **ONNX Runtime:** every model goes through `onnxmltools` first. Check each converted model against Python yourself, because, as the tables above show, some objectives convert without error but predict wrong values. `onnxruntime-react-native` 1.24.3 doesn't include a `Package.swift`, so on iOS it installs through CocoaPods only.

## Reproducing

```sh
pip install xgboost lightgbm numpy onnx onnxmltools onnxruntime
python scripts/compare_onnx.py
```

The script converts every fixture in `test/fixtures/` and prints, for each one, whether it passes, the largest difference and which conversion route did best. Measured in December 2026. Converters change, so check your own models against Python whichever runtime you use.

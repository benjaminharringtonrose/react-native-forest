---
title: Troubleshooting
group: Reference
---

# Troubleshooting

## Installation

### `'Forest' could not be found` or `failed to install the JSI bindings`

The native module isn't in the binary you're running. React Native throws `TurboModuleRegistry.getEnforcing(...): 'Forest' could not be found` when the module isn't registered at all. `[react-native-forest] failed to install the JSI bindings` means the module was found but couldn't install its bindings.

- Rebuild the app after installing. A JS reload is not enough.
- Check that you're on React Native 0.87 or newer, with the New Architecture enabled.
- iOS with Swift Package Manager: run `npx react-native spm sync` and check that its output lists `Self-managed: ReactNativeForest`.
- iOS with CocoaPods: run `npx react-native run-ios --force-pods` and check that `react-native-forest` shows up in the pod install output.
- Android: run `npx react-native config` and check that `react-native-forest` shows `"isPureCxxDependency": true`.
- Expo Go can't load native modules. Use a development build.

## Loading

| Message | Cause and fix |
|---|---|
| `unrecognized model format: expected an XGBoost JSON/UBJSON model or a LightGBM text model` | The data isn't a `save_model` file. Check that a download didn't return an HTML error page, and that bytes weren't decoded as text. |
| `this looks like a LightGBM JSON dump (dump_model()) …` | Save with `booster.save_model("model.txt")` instead. |
| `not an XGBoost model: missing 'learner' …` | A JSON file that isn't an XGBoost model, for example `dump_model` output or a config file. |
| `unsupported XGBoost booster 'gblinear' …` | Linear boosters aren't supported. |
| `could not open model file '…'` | The path doesn't exist or isn't readable. Use an absolute path or a `file://` URL. |
| `model data is empty` | An empty string, buffer or file. |
| `invalid num_class in model`, `invalid max_feature_idx in model`, and other `invalid … in model` | A count in the model's header isn't a non-negative whole number in range. The file is corrupt or was edited; save it again with `save_model`. |
| `model declares N outputs but has only M trees` | The header claims more classes or targets than the file has trees for. The file is corrupt or truncated; save it again with `save_model`. |
| `model source must be a string, ArrayBuffer or Uint8Array` | Pass the file contents, not a `Blob` or a `Response`. Call `await res.arrayBuffer()` first. |

## Predicting

| Message | Cause and fix |
|---|---|
| `row N has X values but the model expects Y` | The row length doesn't match `numFeatures`. Check your feature list against `model.featureNames`. |
| `typed array length X is not a multiple of the model's Y features` | A matrix must have `rows × numFeatures` values. |
| `unknown feature 'name'` | A record key isn't in `featureNames`. This is usually a typo or a renamed column. |
| `this model has no feature names; pass an array instead` | Records need feature names. Train from a DataFrame, or pass arrays in column order. |
| `feature values must be numbers, null or undefined` | A row array contains a string or an object. Encode it as a number first. Booleans in arrays are accepted as 1 and 0. |
| `model has been disposed` | The model was used after `dispose()`. |
| `option 'rawScore' must be a boolean`, `option '…' must be a number` | Fix the options object. |

## Predictions don't match Python

Work through these in order:

1. **Same rows?** Score exactly the same feature values on both sides. Dumping one row as JSON from the app and pasting it into Python is the quickest check.
2. **Same feature order?** Arrays are positional. Compare against `booster.feature_names` (XGBoost) or `booster.feature_name()` (LightGBM).
3. **Missing values.** A sentinel such as `-999` used as `missing=` in training must be passed as `NaN`. See [Missing values](#missing-and-categorical--missing-values).
4. **Categories.** Pass the integer codes from training, not strings, and not codes from a different category list.
5. **Iterations.** If Python predicts with `best_iteration`, pass the matching `iterationEnd`. See [Early stopping](#exporting-models--early-stopping).
6. **Margins versus probabilities.** `output_margin=True` or `raw_score=True` in Python corresponds to `rawScore: true`.
7. **Preprocessing.** Scaling, one-hot encoding or log transforms applied before training must be repeated in the app.

If it still differs, please open an issue with the model file and one row.

## Performance

- Load the model once and reuse it. Loading is far more expensive than predicting.
- Batch with a typed array rather than calling `predictOne` in a loop over thousands of rows.
- Move large batches to `predictAsync`.
- Measure in release builds. The C++ is always compiled with optimisations, but debug builds run your JavaScript much more slowly and add development overhead around every call.

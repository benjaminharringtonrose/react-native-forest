---
title: API reference
group: Reference
---

# API reference

Everything is exported from the package root:

```ts
import {
  loadModel, loadModelAsync, loadModelFromFile, loadModelFromFileAsync,
  nativeVersion, ForestModel, splitRows,
  type PredictOptions, type PredictInput, type FeatureRecord, type FeatureRow,
  type ModelSource, type FormatHint, type ModelFormat, type Missing,
} from 'react-native-forest';
```

## Loaders

### loadModel

```ts
function loadModel(source: ModelSource, format?: FormatHint): ForestModel
```

Parses a model on the calling thread. Throws if the data isn't a supported model. Prefer `loadModelAsync` for models larger than a few hundred kilobytes.

### loadModelAsync

```ts
function loadModelAsync(source: ModelSource, format?: FormatHint): Promise<ForestModel>
```

Copies `source` and parses it on a background thread.

### loadModelFromFile

```ts
function loadModelFromFile(path: string, format?: FormatHint): ForestModel
```

Reads and parses a file natively. `path` is an absolute path or a `file://` URL. The file contents never enter the JS heap.

### loadModelFromFileAsync

```ts
function loadModelFromFileAsync(path: string, format?: FormatHint): Promise<ForestModel>
```

Like `loadModelFromFile`, but reads and parses on a background thread.

### nativeVersion

```ts
function nativeVersion(): string
```

The version of the native runtime, for example `"0.1.0"`. Calling it is also a cheap way to check that the native module is installed.

## ForestModel

A loaded model. You get one from a loader, not from the constructor.

### Properties

| Property | Type | Description |
|---|---|---|
| `format` | `'xgboost' \| 'lightgbm'` | Library the model was trained with. |
| `objective` | `string` | Objective as stored in the model, e.g. `binary:logistic`, `multiclass`. |
| `numFeatures` | `number` | Values each row must have. |
| `numOutputs` | `number` | Outputs per row: the number of classes for multiclass models, of targets or quantiles for multi-output XGBoost models, otherwise 1. |
| `numTrees` | `number` | Total trees. |
| `numIterations` | `number` | Boosting rounds (`numTrees` divided by trees per round). |
| `featureNames` | `readonly string[]` | Names stored in the model. May be empty. |
| `memoryUsage` | `number` | Native bytes held. 0 after `dispose()`. |
| `isDisposed` | `boolean` | Whether `dispose()` has been called. |

### predict

```ts
predict(input: PredictInput, options?: PredictOptions): Float64Array
```

Predicts a batch. Returns `rows × width` values, row-major, where `width` is `numOutputs`, or 1 for `multi:softmax` without `rawScore`. See [Outputs](#predicting--outputs).

### predictAsync

```ts
predictAsync(input: PredictInput, options?: PredictOptions): Promise<Float64Array>
```

Like `predict`, but on a background thread. The input is copied when you call it.

### predictOne

```ts
predictOne(row: FeatureRow | Float32Array | Float64Array | FeatureRecord, options?: PredictOptions): number[]
```

Predicts a single row and returns its outputs as a plain array: `[value]`, or one probability per class. Records are converted with `toRow`.

### predictRows

```ts
predictRows(input: PredictInput, options?: PredictOptions): number[][]
```

Predicts a batch and returns one array per row.

### predictLeaf

```ts
predictLeaf(input: PredictInput, options?: PredictOptions): Float64Array
```

Returns the leaf index reached in each tree, `rows × trees` values, row-major. The options `iterationBegin` and `iterationEnd` select the trees. `rawScore` has no effect.

### predictLeafAsync

```ts
predictLeafAsync(input: PredictInput, options?: PredictOptions): Promise<Float64Array>
```

The background-thread version of `predictLeaf`.

### toRow

```ts
toRow(record: FeatureRecord): Float64Array
```

Builds one row from a record keyed by feature name. Absent keys, `null` and `undefined` become `NaN` (missing). Throws on names that aren't in `featureNames`, and on models that have no feature names. Values are written into a `Float64Array`, so plain-JavaScript callers get no error for other types: `true` becomes 1, `'12'` becomes 12, and a non-numeric string becomes `NaN` and is treated as missing.

### toMatrix

```ts
toMatrix(records: ReadonlyArray<FeatureRecord>): Float64Array
```

Builds a row-major matrix from records, ready for `predict`.

### dispose

```ts
dispose(): void
```

Frees the native model now rather than at garbage collection. Later calls throw `model has been disposed`. In-flight async predictions still complete normally.

## splitRows

```ts
function splitRows(flat: ArrayLike<number>, rows: number): number[][]
```

Splits a flat row-major result into `rows` arrays.

## Types

### PredictOptions

```ts
interface PredictOptions {
  rawScore?: boolean;       // margins instead of transformed predictions (default false)
  iterationBegin?: number;  // first boosting round (default 0)
  iterationEnd?: number;    // one past the last round (default: all)
  numThreads?: number;      // 0 = automatic (default), 1 = calling thread, n = n threads
}
```

### PredictInput

```ts
type PredictInput = Float32Array | Float64Array | FeatureRow | ReadonlyArray<FeatureRow>;
```

### FeatureRow and FeatureRecord

```ts
type Missing = null | undefined;
type FeatureRow = ReadonlyArray<number | Missing>;
type FeatureRecord = Readonly<Record<string, number | Missing>>;
```

### ModelSource

```ts
type ModelSource = string | ArrayBuffer | Uint8Array;
```

Text for XGBoost JSON and LightGBM models. Bytes for XGBoost UBJSON, which can also be passed as bytes for the text formats.

### FormatHint

```ts
type ModelFormat = 'xgboost' | 'lightgbm';
type FormatHint = ModelFormat | 'json' | 'ubj' | 'txt';
```

An optional hint for the loader. Without one, the format is detected from the content, which always works for files written by `save_model`.

- `'json'`, `'ubj'`, `'txt'` and `'lightgbm'` force that parser.
- `'xgboost'` still detects JSON or UBJSON, and fails early if the data is neither.
- The file loaders use the extension (`.json`, `.ubj`, `.txt`) as the hint when you don't pass one.

## Errors

All errors are ordinary `Error` objects with messages that start with `[react-native-forest]`. Async functions reject with the same errors. See [Troubleshooting](#troubleshooting).

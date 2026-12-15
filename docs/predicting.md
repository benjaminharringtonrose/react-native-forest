---
title: Predicting
group: Guides
---

# Predicting

## Input shapes

| Input | Meaning | Copied? |
|---|---|---|
| `Float32Array` / `Float64Array` | row-major matrix, `rows × numFeatures` values | no, read in place |
| `number[]` | one row | converted |
| `number[][]` | one array per row | converted |
| `{ name: value }` (with `predictOne`) | one row keyed by feature name | converted |

Typed arrays are the fastest input for batches: C++ reads their memory directly. A `Float32Array` uses half the memory of a `Float64Array` and gives the same results for XGBoost, which compares features in float32 anyway.

Every row must have exactly `numFeatures` values. Otherwise the call throws, for example `row 3 has 6 values but the model expects 7`.

## One row

```ts
model.predictOne([34, 72.5, 0.31, null, 0, 6, 4]);   // array in feature order
model.predictOne({ age: 34, income_k: 72.5 });       // record; absent keys are missing
model.predictOne(new Float64Array(row));             // typed array
// => number[]: [p] for binary models, one entry per class for multiclass
```

A record must use names from `model.featureNames`. An unknown key throws, for example `unknown feature 'incme_k'`. This catches typos and schema drift that would otherwise silently become missing values.

## A batch

```ts
const X = new Float32Array(rows * model.numFeatures);
// fill X[r * numFeatures + f] ...
const out = model.predict(X);          // Float64Array of rows × outputs
```

To build a matrix from records, use `toMatrix`:

```ts
const X = model.toMatrix(applications.map(toFeatures));
const scores = model.predict(X);
```

`predictRows` does the same for small batches and splits the result into one array per row:

```ts
model.predictRows([[...], [...]]);     // number[][]
```

## Outputs

The result is flat and row-major. The value for row `r` and output `k` is at `out[r * width + k]`.

| Objective | `width` | Values |
|---|---|---|
| regression (`reg:squarederror`, `regression`, …) | 1 | the prediction, after the objective's transform (for example `exp` for Poisson) |
| binary (`binary:logistic`, `binary`, `cross_entropy`) | 1 | probability of the positive class |
| `binary:hinge` | 1 | 0 or 1 |
| `binary:logitraw` | 1 | the margin |
| multiclass (`multi:softprob`, `multiclass`, `multiclassova`) | `numOutputs` | one probability per class |
| `multi:softmax` | 1 | the predicted class index |
| XGBoost multi-target regression, `reg:quantileerror` with several `quantile_alpha` values | `numOutputs` | one value per target, or per quantile in ascending order |
| ranking (`rank:*`, `lambdarank`, `rank_xendcg`) | 1 | the score (higher ranks first) |
| `survival:cox` | 1 | the hazard ratio |
| `survival:aft` | 1 | the predicted survival time |

These are the same values `Booster.predict()` returns in Python.

## Options

Every predict method takes an optional second argument:

```ts
model.predict(X, {
  rawScore: true,      // margins before the link function
  iterationBegin: 0,   // first boosting round to use
  iterationEnd: 100,   // one past the last round to use
  numThreads: 0,       // 0 = automatic, 1 = calling thread only, n = up to n threads
});
```

| Option | Python equivalent |
|---|---|
| `rawScore: true` | XGBoost `output_margin=True`, LightGBM `raw_score=True` |
| `iterationBegin`, `iterationEnd` | XGBoost `iteration_range=(begin, end)`, LightGBM `start_iteration=begin, num_iteration=end - begin` |
| `numThreads` | XGBoost `nthread`, LightGBM `num_threads` |

Iterations count boosting rounds, not trees. A multiclass model with 3 classes has 3 trees per round (`numTrees / numIterations`).

## Leaf indices

```ts
const leaves = model.predictLeaf(X);  // rows × numTrees, row-major
```

For each row, this returns the leaf reached in every tree, the same as `pred_leaf=True` in both libraries. The values are XGBoost node ids or LightGBM leaf indices. Leaf indices are useful as categorical features for a downstream model, or for debugging why two rows score differently. `iterationBegin` and `iterationEnd` work here too, and `predictLeafAsync` is the background-thread version.

## Model information

```ts
model.format;            // 'xgboost' | 'lightgbm'
model.objective;         // 'binary:logistic', 'multiclass', ...
model.numFeatures;       // values per row
model.numOutputs;        // classes, or targets / quantiles for multi-output XGBoost models; else 1
model.numTrees;
model.numIterations;     // boosting rounds
model.featureNames;      // readonly string[], possibly empty
model.memoryUsage;       // native bytes, 0 once disposed
model.isDisposed;
```

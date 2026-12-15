---
title: Performance
group: Internals
---

# Performance

## Benchmarks

Single-threaded, 500 trees, 30 features and 10,000 rows, compared with each library's own C++ predictor called from Python:

| Model | Batch | Single row | Reference library |
|---|---|---|---|
| XGBoost, depth 6 | **2.25 µs/row** | 3.8 µs | XGBoost 3.4 `inplace_predict`: 2.75 µs/row |
| LightGBM, 63 leaves | **20.4 µs/row** | 10.7 µs | LightGBM 4.7 `predict`: 32–36 µs/row |

For batches, that makes it about 1.2× faster than XGBoost and about 1.6× faster than LightGBM. Float32 and float64 input run at the same speed for XGBoost models. For LightGBM models, float32 input was about 10% slower in this benchmark.

Measured on an Apple M4 (macOS). The ratios depend on the CPU, and phones are slower in absolute terms. To measure your own model:

```sh
npm run bench -- path/to/model.json 10000
```

The [example app](#example-app) has an on-device benchmark too. For a comparison with ONNX Runtime on the same models, see [Compared with ONNX Runtime](#compared-with-onnx).

### One row at a time

The batch numbers compare optimised C++ with optimised C++. Single rows are different, and they are what an app usually does: score this user, this cart, this transaction. Every call from Python pays a fixed cost before any tree is walked:

| Scoring one row, XGBoost, 500 trees | Time per call |
|---|---|
| Python: `booster.predict(DMatrix(row))` | ~120 µs |
| Python: `booster.inplace_predict(row)` | ~45 µs |
| react-native-forest: one row in C++ | 3.8 µs |
| react-native-forest: `predict()` on a one-row `Float64Array` from JS, through JSI (Hermes) | about 2 µs for a 150-tree model |

Measured on the same Apple M4. LightGBM's per-call overhead from Python is smaller: one row takes about 26 µs with `booster.predict`, against 10.7 µs here.

So scoring on the device is not just "as fast as the server": it is faster than the server's own prediction call, before any network time is added.

## Where the time goes

Tree inference is limited by memory access and branch prediction, not arithmetic. Each step of a tree walk loads a node, compares one feature and jumps to a child that depends on the data. A CPU cannot predict that jump, so a naive walk stalls at every level. Six techniques avoid most of those stalls.

### 1. Dense layout for shallow trees

Trees of depth 8 or less (almost all XGBoost models) are compiled into a complete binary tree stored as an array, heap style. The child of node `i` is `2i + 1 + dir`. It is computed, not loaded, and `dir` comes from a comparison rather than a branch. The walk always takes exactly `depth` steps, with no data-dependent branches. Leaves that end early are padded, so they repeat their value down to the full depth.

### 2. Half-size nodes for XGBoost

XGBoost stores thresholds as float32 and compares features as float32. Its trees are compiled into 8-byte nodes: a float32 threshold, plus a feature index whose top bit flags the rare splits that need the slow path. A general node needs 16 bytes. With half-size nodes, the split nodes of a 500-tree, depth-6 model take about 0.25 MB instead of 0.5 MB, so far more of the model stays in cache. This matters most on phones, whose caches are smaller than a server's.

Float64 input (a `Float64Array`, or numbers converted from JS arrays) is converted to float32 once per block of 64 rows, rather than at every comparison. This applies when the model has at least a quarter as many trees as features, which covers nearly all models. That takes the conversion off the critical path of every tree walk.

Both changes are exact: the comparisons are the same float32 comparisons XGBoost makes. Together they made XGBoost batches about 1.2× faster on an Apple M4. LightGBM thresholds are true float64 values, so LightGBM models keep 16-byte nodes.

### 3. Row blocks

Batches are processed in blocks of 64 rows. Each tree is walked for the whole block while its nodes are hot in cache, before moving to the next tree.

### 4. Eight rows in lockstep

Within a block, eight rows go through a tree together. Their paths are independent, so the CPU overlaps their memory loads. A single row is a chain of dependent loads; eight rows are eight chains the out-of-order core can run in parallel.

### 5. Tree interleaving for single rows

With only one row, there are no other rows to overlap with. Instead, the same row walks eight trees at once.

### 6. A slow path out of line

Missing values, zero-as-missing and categorical splits are rare at any given node, but checking for them costs on every node. The fast path checks one flag per node and jumps to a separate slow path only when needed, so ordinary numeric splits pay almost nothing.

### Deep trees

LightGBM grows trees leaf-wise, which produces deep, unbalanced trees where a dense layout would waste memory. Trees deeper than 8 use a compact pointer layout instead, and short paths finish early. That is why LightGBM models cost more per tree than XGBoost models of similar size.

## Zero-copy input

`Float32Array` and `Float64Array` inputs are read straight from the JavaScript `ArrayBuffer` through JSI. A batch of 100,000 rows isn't copied, converted or serialised. (Async calls are the exception: they copy the input, because the JS heap can't be read safely from another thread.)

## Practical tips

- Load once and keep the model.
- Batch with typed arrays.
- For XGBoost models, `Float32Array` input uses half the memory of `Float64Array`, with the same speed and the same results. For LightGBM models it is slightly slower, and it can change results, because LightGBM compares in float64.
- Use `predictAsync` for anything over a few thousand rows.
- Fewer, shallower trees are faster. If a model is too slow, the biggest win is usually a smaller model, not a faster runtime.

---
title: Performance
group: Internals
---

# Performance

## Benchmarks

Single-threaded, 500 trees, 30 features and 10,000 rows, compared with each Python package's own C++ predictor:

| Model | Batch | Single row | Reference library |
|---|---|---|---|
| XGBoost, depth 6 | **5.1 µs/row** | 6.6 µs | XGBoost 3.4 `inplace_predict`: 4.8 µs/row |
| LightGBM, 63 leaves | **13.4 µs/row** | ~21 µs | LightGBM 4.7 `predict`: 22.9 µs/row |

Measured on x86-64 Linux (Xeon at 2.3 GHz). Phones are slower in absolute terms, but the relative costs carry over. To measure your own model:

```sh
npm run bench -- path/to/model.json 10000
```

The [example app](#example-app) has an on-device benchmark too.

## Where the time goes

Tree inference is limited by memory access and branch prediction, not arithmetic. Each step of a tree walk loads a node, compares one feature and jumps to a child that depends on the data. A CPU cannot predict that jump, so a naive walk stalls at every level. Five techniques avoid most of those stalls.

### 1. Dense layout for shallow trees

Trees of depth 8 or less (almost all XGBoost models) are compiled into a complete binary tree stored as an array, heap style. The child of node `i` is `2i + 1 + dir`. It is computed, not loaded, and `dir` comes from a comparison rather than a branch. The walk always takes exactly `depth` steps, with no data-dependent branches. Leaves that end early are padded, so they repeat their value down to the full depth.

### 2. Row blocks

Batches are processed in blocks of 64 rows. Each tree is walked for the whole block while its nodes are hot in cache, before moving to the next tree.

### 3. Eight rows in lockstep

Within a block, eight rows go through a tree together. Their paths are independent, so the CPU overlaps their memory loads. A single row is a chain of dependent loads; eight rows are eight chains the out-of-order core can run in parallel.

### 4. Tree interleaving for single rows

With only one row, there are no other rows to overlap with. Instead, the same row walks eight trees at once.

### 5. A slow path out of line

Missing values, zero-as-missing and categorical splits are rare at any given node, but checking for them costs on every node. The fast path checks one flag per node and jumps to a separate slow path only when needed, so ordinary numeric splits pay almost nothing.

### Deep trees

LightGBM grows trees leaf-wise, which produces deep, unbalanced trees where a dense layout would waste memory. Trees deeper than 8 use a compact pointer layout instead, and short paths finish early. That is why LightGBM models cost more per tree than XGBoost models of similar size.

## Zero-copy input

`Float32Array` and `Float64Array` inputs are read straight from the JavaScript `ArrayBuffer` through JSI. A batch of 100,000 rows isn't copied, converted or serialised. (Async calls are the exception: they copy the input, because the JS heap can't be read safely from another thread.)

## Practical tips

- Load once and keep the model.
- Batch with typed arrays.
- Prefer `Float32Array` for XGBoost models: half the memory and the same results.
- Use `predictAsync` for anything over a few thousand rows.
- Fewer, shallower trees are faster. If a model is too slow, the biggest win is usually a smaller model, not a faster runtime.

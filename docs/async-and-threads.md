---
title: Async and threads
group: Guides
---

# Async and threads

React Native runs your JavaScript on one thread. A synchronous call that takes 50 ms drops three frames. react-native-forest gives you two ways to keep the JS thread free: async APIs and multithreaded batches.

## How long things take

Single-row predictions take a few microseconds, so call them synchronously wherever you like. Batches and large models are where it adds up:

| Work | Typical cost (Apple M4, one thread, 500 trees) | Recommendation |
|---|---|---|
| one row | 4–11 µs | `predictOne`, synchronously |
| 1,000 rows | 2–20 ms | either |
| 100,000 rows | 0.2–2 s | `predictAsync` |
| loading a multi-MB model | milliseconds or more, growing with size | `loadModelAsync` / `loadModelFromFileAsync` |

The low end is an XGBoost model of depth 6, and the high end a LightGBM model with 63 leaves. Phones are slower than the desktop CPU these numbers come from. Measure on your target devices, for example with the [example app's benchmark](#example-app).

## Async APIs

```ts
const model = await loadModelFromFileAsync(path);
const scores = await model.predictAsync(X);
const leaves = await model.predictLeafAsync(X);
```

These copy the input, run on a background thread, and resolve the promise back on the JS thread through React Native's `CallInvoker`. Because the input is copied, you may reuse or modify `X` as soon as the call returns. On failure the promise rejects with the same error the synchronous call would throw.

You can run several async calls at the same time, on the same model or on different ones. Loaded models are immutable, so concurrent reads are safe.

## Multithreaded batches

`numThreads` controls how many threads one batch uses:

| Value | Behaviour |
|---|---|
| `0` (default) | Automatic. Small batches run on the calling thread. Large batches are split across up to 8 threads, based on the core count and the amount of work. |
| `1` | Always on the calling thread. |
| `n` | Up to `n` threads. Each thread gets whole 64-row blocks, so small batches use fewer threads. |

Results are bit-for-bit identical whatever the thread count, because rows are split on fixed block boundaries.

Inside `predictAsync`, automatic threading still applies: a large async batch runs in parallel off the JS thread. Pass `numThreads: 1` if you would rather leave the other cores to your UI.

## Disposing during async work

`dispose()` is safe while a `predictAsync` is in flight. That prediction completes normally, and the native memory is released once it finishes. Calls made after `dispose()` throw `model has been disposed`.

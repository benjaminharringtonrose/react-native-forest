# JSI bindings (`cpp/ForestJsi.*`) and the TS wrapper (`src/`)

`ForestJsi` depends only on `jsi.h`. Nothing React Native–specific belongs here, because
`test/jsi/jsi_host.cpp` runs it inside a bare Hermes runtime with its own dispatcher (a mutex
queue drained on the main thread).

## `installForest(rt, dispatcher)`

- Defines `globalThis.__forest = { version, loadModel, loadModelFromFile, loadModelAsync?, loadModelFromFileAsync? }`.
- If `dispatcher` is empty, the `*Async` functions are **not installed**, and the model host object
  hides `predictAsync` / `predictLeafAsync`.
- `version` comes from `kVersion`. Keep it in sync with `package.json`.

## `ModelHostObject`

- Owns `shared_ptr<Model>`; `dispose()` resets it. Metadata getters then return `undefined`, and
  predict throws `model has been disposed`. The TS wrapper snapshots metadata in its constructor, so
  `ForestModel` fields stay valid after dispose (`memoryUsage` returns 0).
- `set()` throws (read-only). If you add a property, add it to `getPropertyNames()` too.
- Functions are created per `get()` and capture `shared_from_this()`.

## Input handling

- Accepted: `Float32Array` / `Float64Array` (row-major, length must be a multiple of
  `numFeatures`), `number[]` (one row), `number[][]`. Cells can be number, `null`/`undefined` (NaN)
  or boolean (1/0). Other typed arrays are rejected with a specific message.
- Typed arrays are identified via `instanceof` against the global constructors and read
  **in place** from their `ArrayBuffer`, honoring `byteOffset` (with a bounds check).
- Ordering matters: `inspectInput` (shape) runs first, then the output `Float64Array` is allocated,
  then `resolveInputData` fetches raw pointers. Allocating JS objects can move or invalidate buffer
  pointers, so **don't take a raw data pointer and then allocate**.
- Model sources: string, `ArrayBuffer`, `Uint8Array` (or any typed array view). Always copied into
  a `std::string`.

## Options (`readOptions`)

`rawScore` (bool), `iterationBegin`, `iterationEnd`, `numThreads` (finite numbers, truncated to int32).
**JS default `numThreads` is 0 (automatic)**, while the C++ `PredictOptions` default is 1.
Wrong types throw `option '<name>' must be ...`.

## Async model

- `predictAsync`: the input is copied (`Input::detach()`), then `makePromise` → `runInBackground`
  spawns a **detached `std::thread`** holding its own `shared_ptr<Model>`, so `dispose()`
  mid-flight is safe. The result goes back through `dispatcher` to the JS thread, where it's copied
  into a new `Float64Array`.
- All JS handles (`Deferred` resolve/reject) are moved into the dispatched callback so they're
  released on the JS thread. Never touch `jsi::Value`s off the JS thread.
- Exceptions in `work` reject with `[react-native-forest] <what()>`.
- In RN the dispatcher holds a weak `CallInvoker`. If the runtime is gone, the callback is dropped.

## Errors

`throwJs` → `jsi::JSError("[react-native-forest] " + msg)`. C++ `std::exception`s from the
loader/model are caught and rethrown this way. `test/jsi/jsi_test.js` asserts on message
patterns, so update it when you change wording.

## TS wrapper contract (`src/`)

- `types.ts` `NativeForestModel` / `NativeForest` must mirror what the host objects expose.
- `ForestModel` adds JS-only helpers. `predictOne` accepts an array, a typed array or a record.
  `toRow` maps names via `featureNames`: unknown keys throw, absent keys become NaN, and models
  without feature names throw. `predictRows` splits via `splitRows`. Multiclass `multi:softmax`
  returns 1 value per row unless `rawScore` is set.
- Public exports live in `src/index.ts`. Exported types are part of the API, so document additions in
  `docs/api-reference.md`.

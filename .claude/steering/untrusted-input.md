# Untrusted input: model files and JS arguments

Apps download models and load them with `loadModel` / `loadModelFromFile`, so treat every model
file as hostile. A bad file must fail with an error. It must never crash, hang, read out of
bounds or exhaust memory. The same applies to anything that comes in from JavaScript.

## What protects the loader today

| Layer | Protection |
|---|---|
| `JsonValue` (JSON and UBJSON) | Nesting capped at `kMaxDepth = 256` (`document nested too deeply`); truncated input throws |
| `appendTree()` (`ModelLoader.cpp`) | Rejects dangling child references and cycles while re-emitting nodes in pre-order |
| Loader checks | Array lengths per tree agree; category values are in `[0, 2^24)`; category bitsets fit in `uint16_t` words; `base_score` has one entry per output; DART weights have one entry per tree; LightGBM tree count is a multiple of trees per iteration |
| `Model::validate()` | Children point forward within their tree; leaves point to themselves; split features are in `[0, numFeatures)`; category bitsets are in range; recorded depths are exact; tree metadata sizes agree |
| JSI layer (`ForestJsi.cpp`) | Typed arrays are bounds-checked against their `ArrayBuffer` (including `byteOffset`); row length must equal `numFeatures`; typed-array length must be a multiple of it; options are type-checked |

Traversal (`ForestModel.cpp`) trusts these invariants and does no checks of its own, for speed.
So **every new field read from a file needs a check in the loader or in `validate()`** before
traversal or accumulation can use it.

## Rules for new loader code

- Use `find()` for optional keys and check the type. `operator[]` throws on a missing key, which
  is fine for required ones.
- **Range-check numbers from the file before casting.** `static_cast<int32_t>(double)` is
  undefined behavior when the value is out of range, NaN or infinite. Today the loader casts
  `num_feature`, `num_class` and `num_parallel_tree` this way, and LightGBM header values go
  through `std::atoi`, which is also undefined on overflow.
- **Bound every allocation by the input size.** A count read from the file must not drive an
  allocation larger than the file could justify.
- Cross-check counts against each other (number of trees, nodes, outputs), and report the
  mismatch with a message that names the file part, as the existing errors do.
- Errors are `std::runtime_error` via `fail()`; the JSI layer adds `[react-native-forest] `.

## Known gaps

- **Unbounded allocation from LightGBM `num_class` (confirmed).** About 100 bytes of LightGBM
  text with `num_class=2000000000` and a matching `num_tree_per_iteration` makes `finishHeader()`
  call `baseMargin.assign(2e9, 0.0)`, a 16 GB allocation, before any tree is read. Under ASan with
  a 1 GB allocation cap it aborts in `vector::assign`. On a phone this is an out-of-memory kill.
  Fix: cap `num_class` (and `max_feature_idx`) at a sane limit, or require the trees to justify it.
- **No fuzzing.** Coverage of hostile input is the handful of cases in `errorCases()`
  (`test/cpp/forest_test.cpp`) plus ASan/UBSan over the fixtures. A libFuzzer target around
  `forest::loadModel` (all three formats, seeded with the fixtures), followed by predicting one
  row with each loaded model, would be the most effective addition.
- **No size limits.** `loadModelFromFile` reads the whole file into memory, and a model source
  from JS is copied whole. There is no cap on file size, trees or nodes.
- **`numThreads` from JS is not capped.** The automatic setting is capped at 8 threads, but an
  explicit `numThreads: 1000000` starts one thread per 64-row block. In a 1,280,000-row test on an
  Apple M4 that was 20,000 short-lived threads, and it completed. It hasn't been tested on a
  phone, and if starting a thread fails, the half-built `std::thread` pool in `parallelRows` would
  call `std::terminate`.

## Testing hostile input

- Add a case to `errorCases()` for every new rejection, using `expectThrow(…)`.
- Run the sanitizer build (`-DFOREST_SANITIZE=ON`).
- To test memory exhaustion without exhausting the machine, run the ASan build with
  `ASAN_OPTIONS=max_allocation_size_mb=1024:allocator_may_return_null=1`. A huge allocation then
  fails fast instead of being attempted.

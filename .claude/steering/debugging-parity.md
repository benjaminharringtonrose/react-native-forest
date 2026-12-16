# Debugging a parity failure

Use this when `forest_test` reports a mismatch against the Python reference, or when a user
reports predictions that differ from Python. The parity rules themselves are in
[cpp-core.md](cpp-core.md). For failures caused by a new library release, start with
[upstream-formats.md](upstream-formats.md).

## Read the failure line

```
FAIL forest_test.cpp:118: xgb_binary predict: 3/60 mismatches, worst at 41: got 0.73 want 0.74
```

- The label after the fixture name says which output failed: `predict`, `raw`, `leaf`,
  `predict(float32)`, `predict(threads=4)`, `predict (pointer layout)`, `leaf (dense layout)`,
  `predict(row by row)` or `predict(stride)`.
- `worst at N` is a flat index into the output. For `predict` and `raw` the row is
  `N / outputsPerRow`; for `leaf` it is `N / (number of trees used)`, and the remainder is the tree.
- To see one fixture only: `./build/test/forest_test test/fixtures 2>&1 | grep <fixture name>`.
  The harness has no name filter, and its error-case checks expect `xgb_binary.json`,
  `xgb_binary_ubj.ubj` and `lgb_binary.txt` to be present, so don't point it at a directory with
  one fixture.

## Narrow it down in this order

Each output depends on the one before it, so the first one that fails locates the bug.

1. **`leaf` wrong**: the walk takes a different path. Check, for the failing tree and row:
   - The comparison. XGBoost uses `x < split` in **float32** (both feature and threshold);
     LightGBM uses `x <= threshold` in float64. A value within float32 rounding of a threshold is
     the classic cause.
   - Missing values: NaN, LightGBM zero-as-missing (`|x| <= 1e-35`), and `default_left`.
   - Categorical splits: in-set goes **right** in XGBoost and **left** in LightGBM; NaN, negative
     and infinite values each have a fixed direction (see the table in cpp-core.md).
   - Node order: the loader re-emits nodes in pre-order. A leaf *id* mismatch with the right leaf
     *value* means the id mapping is wrong, not the walk.
2. **`leaf` right, `raw` wrong**: the path is right but the sum isn't. Check leaf values,
   `base_score` (and its conversion to a margin, which is float32 for XGBoost), DART
   `weight_drop`, the tree's output group, and the iteration range.
3. **`raw` right, `predict` wrong**: the transform. Check the objective's mapping in
   `xgboostTransform()` or `applyLightGBMObjective()`, and LightGBM `average_output`, which
   applies to transformed output only.
4. **Reference right, but a variant differs from the batch result** (`threads=4`, `row by row`,
   `stride`, a layout): these must be bit-identical, at zero tolerance.
   - `row by row` only: `accumulateRowAcrossTrees` must add leaf values in tree order.
   - One layout only: the change was made in one layout but not the other, or in `DenseNode` but
     not `DenseNodeF32`.
   - `threads=4` only: a chunk boundary not aligned to `kRowBlock`, or shared state between threads.
5. **Only `predict(float32)` wrong**: the float32 input path or `convertRowsToFloat`.

## Getting ground truth from Python

For one fixture row, the reference libraries can show every step:

```python
import json, numpy as np, xgboost as xgb
case = json.load(open("test/fixtures/xgb_binary.expected.json"))
row = np.array([[np.nan if v is None else v for v in case["input"][41]]])
bst = xgb.Booster(model_file="test/fixtures/" + case["model"])
d = xgb.DMatrix(row)
bst.predict(d, pred_leaf=True)        # leaf id per tree
bst.predict(d, output_margin=True)    # raw margin
bst.predict(d, output_margin=True, iteration_range=(i, i + 1))  # one round, plus base_score
bst.get_dump()[t]                     # the text of tree t, with its thresholds
```

Subtract the margin of an empty model (`base_score` converted to a margin) from a single round's
margin to get that round's leaf values.

For LightGBM: `Booster(model_file=…)`, then `predict(row, pred_leaf=True)`,
`predict(row, raw_score=True)`, `predict(row, start_iteration=i, num_iteration=1, raw_score=True)`
for one iteration's contribution, and `dump_model()["tree_info"][t]` for a tree's structure.

On the C++ side, `PredictOptions` `iterationBegin` / `iterationEnd` give the same per-iteration
slices, and `compile(0)` / `compile(64)` force the pointer or the dense layout (both are used by
the test).

## When the threshold sits on a float32 boundary

XGBoost stores thresholds as float32. Convert the row value with `np.float32(x)` and compare it
with the threshold from `get_dump()` before assuming the walk is wrong. A float64 comparison that
"looks" correct often isn't what XGBoost does.

## Fixing it

- Add or extend a fixture that reproduces the failure before changing code (see "Adding a
  fixture" in [testing-and-ci.md](testing-and-ci.md)).
- Fix both layouts and both dense node types.
- Rerun `npm run test:cpp` and the sanitizer build, or the `verify` skill.

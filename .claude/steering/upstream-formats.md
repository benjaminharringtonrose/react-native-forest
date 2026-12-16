# Upstream formats: XGBoost and LightGBM versions

The loader reads files written by many releases of two libraries that change their formats
without warning. This file collects what is known about those versions and what to do when
upstream changes. The parsing code is in `cpp/ModelLoader.cpp`; the parity semantics are in
[cpp-core.md](cpp-core.md).

## The early warning: the `fixtures` CI job

`fixtures` in `.github/workflows/ci.yml` installs the **latest** xgboost, lightgbm and numpy,
reruns `scripts/generate_fixtures.py` and runs `forest_test` on the result. The committed fixtures
keep passing in `core`, so if `fixtures` fails while `core` passes, an upstream release changed
something. Typical causes:

| Symptom in `forest_test` | Likely cause |
|---|---|
| `load failed: …` or `threw: …` | A key renamed, moved or retyped (string ↔ number, bool ↔ int, scalar ↔ array) |
| `leaf` mismatches | Tree layout or split semantics changed (node ordering, categorical encoding, missing handling) |
| `raw` mismatches, `leaf` fine | Leaf values, `base_score` handling or DART weights changed |
| `predict` mismatches, `raw` fine | An objective's output transform changed |
| Size mismatch (`size X != Y`) | Output shape changed (number of outputs per row, or how leaves are reported) |
| Python error while generating | A training parameter was renamed or removed; fix `generate_fixtures.py` |

## Playbook when `fixtures` fails

1. **Reproduce it locally** with the same versions as CI (`pip install -U xgboost lightgbm numpy`,
   then `python scripts/generate_fixtures.py` and `npm run test:cpp`). Note the versions.
2. **Find the difference.** Save the same model with the old and new versions and diff the files
   (`python -m json.tool` for JSON). For behavior changes, compare predictions on one row. The
   method is in [debugging-parity.md](debugging-parity.md).
3. **Decide which kind of change it is:**
   - *Layout only* (same predictions, different file): accept both layouts in the loader. Keep
     the old layout loading: users have models saved by every release. If it's XGBoost JSON, add a
     `legacy_variant()`-style case so the old layout keeps a fixture after the new one replaces it.
   - *Behavior change* (the library now predicts differently for the same trees): match the new
     behavior **only for files written by the new version**. Models saved before still predict the
     old way in the old library. Branch on the version recorded in the file (`version` in XGBoost
     JSON, `version=` in the LightGBM header), and keep a fixture for each side. This needs an old
     library version to generate the old fixture; record the exact pin in the script.
4. **Update the docs**: `docs/supported-models.md` (formats, version ranges), the README table, and
   `docs/exporting-models.md` if save instructions changed.
5. Commit with the library versions in the message.

## XGBoost: known layout differences

All of these load today. Keep them loading.

| Item | Older | Newer | Handled in |
|---|---|---|---|
| `base_score` | Scalar string `"5E-1"` (< 3.0) | Vector string `"[5E-1]"`, one entry per output (3.x); a plain number also occurs | `parseBaseScore()` strips brackets and commas, then reads every number |
| `base_score` meaning | A probability or mean in label space | Same | `probToMargin()` converts it to a margin, except `binary:logitraw`, whose value is already a margin. Stored as float32 |
| DART | `gradient_booster = {"name": "dart", "gbtree": {"model": …}, "weight_drop": […]}` | 3.4+: a `gbtree` booster with `weight_drop` inside `model` | `loadXGBoost()` looks in both places |
| `default_left` | Booleans (1.x) | Integers 0/1 | Read as numbers |
| Trees per round | `num_parallel_tree` in `gbtree_model_param` | `iteration_indptr` | Uses `iteration_indptr` when it's uniform, otherwise `num_parallel_tree × groups`; an irregular layout is treated as one iteration |
| Multiple targets | n/a | `num_target`, one tree per target (`multi_strategy="one_output_per_tree"`) | `numGroups = max(num_class, num_target, 1)` |
| Multi-output trees | n/a | `size_leaf_vector > 1` (`multi_strategy="multi_output_tree"`) | **Rejected** at load |
| Categorical splits | n/a (before 1.5) | `split_type`, `categories`, `categories_nodes`, `categories_segments`, `categories_sizes` | `lowerXGBoostTree()` |
| `save_raw()` | 1.7 / 2.0 default to the deprecated binary format | 3.4 returns the same UBJSON as `save_model` | Binary format is **not** read; the docs tell users to use `save_model` |
| Quantile output | n/a | `reg:quantileerror` with several `quantile_alpha` values; `predict` sorts each row ascending | `Transform::Sort` (raw margins are not sorted) |

The fixtures cover 3.x JSON and UBJSON directly, and 1.x JSON only through `legacy_variant()`
(`xgb_legacy_binary`, `xgb_legacy_dart`, stamped `version: [1, 7, 6]`). No fixture comes from a
real 1.x or 2.x install. Treat claims about those versions as covered only as far as
`legacy_variant()` reproduces them.

## LightGBM: format facts

- The text model starts with `tree`, then `version=v…`, then a header of `key=value` lines and
  bare flags (`average_output`). Trees start at `Tree=<n>` and the model ends at `end of trees`.
  Anything after that (feature importances, parameters) is ignored. CRLF line endings load.
- Header keys used: `num_class`, `num_tree_per_iteration` (must equal `num_class`),
  `max_feature_idx` (features = this + 1), `objective`, `feature_names`, and the `average_output`
  flag (random forests).
- The `objective` line carries options as extra words, such as `sigmoid:1` and `sqrt`.
  `applyLightGBMObjective()` reads them.
- `decision_type` packs the categorical bit, `default_left` and the missing type
  (none / zero / NaN) into one integer per node.
- Categorical splits index `cat_boundaries` / `cat_threshold`.
- `is_linear=1` (linear trees) is **rejected** at load.
- `dump_model()` JSON is detected (`tree_info` and `objective` keys) and **rejected** with a
  message telling the user to use `save_model`.

## Not covered by any fixture

- Files written by XGBoost 1.x or 2.x themselves (only the simulated 1.7.6 layout).
- Library releases other than the ones the committed fixtures came from: XGBoost 3.4.1 (the
  `version` stamped in each fixture) and LightGBM 4.7.0 (per commit 4c5d9c1), plus whatever CI's
  `fixtures` job installs.
- The XGBoost deprecated binary format.

When you touch the loader for any of these, consider adding a fixture generated with a pinned
old version (for example in a separate script or CI job), instead of relying on the latest release.

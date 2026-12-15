---
title: Exporting models
group: Guides
---

# Exporting models

react-native-forest reads the files the training libraries write with `save_model`. You don't need a conversion step or a special exporter.

| Library | Save with | File | Load as |
|---|---|---|---|
| XGBoost | `booster.save_model("model.json")` | JSON | `string` |
| XGBoost | `booster.save_model("model.ubj")` | UBJSON (binary JSON) | `ArrayBuffer` / `Uint8Array` |
| LightGBM | `booster.save_model("model.txt")` | text | `string` |

The format is detected from the content. A file extension or format hint is never required.

## XGBoost

```python
import xgboost as xgb

booster = xgb.train(params, dtrain, num_boost_round=300)
booster.save_model("model.json")   # readable, diffable
booster.save_model("model.ubj")    # smaller, faster to parse
```

With the scikit-learn API, save the underlying booster:

```python
clf = xgb.XGBClassifier(n_estimators=300).fit(X, y)
clf.get_booster().save_model("model.json")
```

Models saved by XGBoost 1.x, 2.x and 3.x all load. That includes the older layouts with a scalar `base_score` and the 3.x layouts with a vector `base_score` and DART `weight_drop` stored with the trees.

> **Do not use** `booster.dump_model()` or pickle. They are different formats, and only `save_model` output is supported. Avoid `save_raw()` too: XGBoost 3.4 returns the same UBJSON as `save_model`, which loads, but XGBoost 1.7 and 2.0 default to a legacy binary format that doesn't.

### Early stopping

With early stopping, XGBoost may keep rounds after the best one. If your Python code predicts with only the best rounds, pass the same range in the app. The scikit-learn wrapper does this automatically, and with `Booster.predict` you write `iteration_range=(0, booster.best_iteration + 1)`.

```ts
model.predict(X, { iterationEnd: bestIteration + 1 });
```

## LightGBM

```python
import lightgbm as lgb

booster = lgb.train(params, train_set, num_boost_round=300)
booster.save_model("model.txt")
```

With the scikit-learn API:

```python
clf = lgb.LGBMClassifier(n_estimators=300).fit(X, y)
clf.booster_.save_model("model.txt")
```

When early stopping found a best iteration, `save_model()` saves trees only up to that iteration by default. The file already matches what `booster.predict(X)` returns in Python, so you need no options.

> `booster.dump_model()` produces a JSON dump that cannot be loaded. The error message says so and tells you to use `save_model("model.txt")` instead.

## Feature names

If the model stores feature names, you can predict from records keyed by name with `predictOne({ ... })` and `toRow(...)`. Both libraries store names automatically when you train from a pandas DataFrame:

- **XGBoost:** `DMatrix(df)`, or the scikit-learn API with a DataFrame.
- **LightGBM:** `Dataset(df)`, or the scikit-learn API with a DataFrame.

Without names, pass features as arrays in training column order. `model.featureNames` shows what was stored.

## Feature order and preprocessing

The model only sees numbers in a fixed column order. Anything your training pipeline did before the booster has to be repeated in the app, because the model file doesn't contain it. That includes scaling, one-hot encoding, bucketing, log transforms and category-to-code mappings.

A good habit is to ship a small schema alongside the model:

```json
{
  "model": "churn-2026-11.ubj",
  "features": ["tenure_months", "monthly_spend", "plan"],
  "categories": { "plan": ["basic", "plus", "pro"] }
}
```

## Size

Model size grows with the number of trees and leaves. As a reference point, the example app's XGBoost model has 150 trees of depth 4 and is about 300 KB as JSON. UBJSON is smaller, because numbers are stored in binary.

After loading, the text is discarded and only the compiled trees remain. `model.memoryUsage` reports that native footprint in bytes.

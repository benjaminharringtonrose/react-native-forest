---
title: Missing and categorical values
group: Guides
---

# Missing and categorical values

Encoding the inputs the same way as in training is the most common thing to get wrong when moving a model into an app. The model will happily score whatever numbers you give it.

## Missing values

Pass `NaN`, `null` or `undefined`. In a record, leaving the key out means the same thing.

```ts
model.predictOne({ age: 41, years_employed: null });       // explicit
model.predictOne({ age: 41 });                             // every other feature is missing
model.predictOne([41, NaN, 0.2, undefined, 0, 3, 2]);      // in an array
```

A missing value goes down each split's learned default branch, exactly as it did during training:

| | How missing values are handled |
|---|---|
| XGBoost | `NaN` follows each split's `default_left` direction. |
| LightGBM | Per split, as trained: `NaN` as missing (the default), zero as missing (`zero_as_missing=true`), or no missing handling, in which case `NaN` is treated as 0. |

### Sentinel values

If training used a sentinel such as `DMatrix(X, missing=-999)` or `-1` for "unknown", the model learned from those rows as missing. Map the sentinel to `NaN` before predicting:

```ts
const clean = (v: number) => (v === -999 ? NaN : v);
```

If instead the sentinel was a real value during training, with no `missing=` argument, keep passing it unchanged.

## Categorical features

Both libraries can split natively on categories: XGBoost with `enable_categorical=True`, LightGBM with `categorical_feature`. These models load and predict like any other. Pass each category as the **integer code** it had during training:

```ts
const PLAN_CODES = { basic: 0, plus: 1, pro: 2 }; // from training: df.plan.cat.categories
model.predictOne({ plan: PLAN_CODES[user.plan], tenure_months: 14 });
```

With pandas, the code is the position in `df[col].cat.categories`, which is what `.cat.codes` gives you. Export that list with the model, because the codes depend on the categories that were present in the training data.

| | Unseen or invalid category | Missing category |
|---|---|---|
| XGBoost | Follows the split's "not in set" branch. | Default direction. |
| LightGBM | Negative or unseen codes follow the "not in set" branch. | Treated like "not in set", as LightGBM does. |

This matches the libraries' own behaviour, so a category that appears only in production is handled the same way as in Python.

## One-hot and other encodings

If the pipeline one-hot encoded a column or applied any other transform before training, the model only knows the transformed columns. Rebuild them in the app in the same order. `model.featureNames` lists the columns the model expects.

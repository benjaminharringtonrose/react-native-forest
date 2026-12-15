---
title: Supported models
group: Reference
---

# Supported models

## At a glance

| | XGBoost | LightGBM |
|---|---|---|
| File formats | JSON, UBJSON (1.x–3.x layouts) | text model |
| Boosters | `gbtree`, `dart`, random forests (`num_parallel_tree`) | `gbdt`, `dart`, `goss`, `rf` |
| Missing values | `NaN` follows the learned default | `NaN`, zero-as-missing or none, as trained |
| Categorical splits | yes | yes |
| Iteration ranges | yes | yes |
| Raw scores | yes | yes |
| Leaf indices | yes | yes |

## XGBoost objectives

| Objective | Output |
|---|---|
| `reg:squarederror`, `reg:squaredlogerror`, `reg:pseudohubererror`, `reg:absoluteerror`, `reg:quantileerror` | identity |
| `reg:logistic`, `binary:logistic` | sigmoid probability |
| `binary:logitraw` | margin |
| `binary:hinge` | 0 or 1 |
| `multi:softprob` | probability per class |
| `multi:softmax` | class index |
| `count:poisson`, `reg:gamma`, `reg:tweedie` | `exp(margin)` |
| `survival:cox` | hazard ratio, `exp(margin)` |
| `survival:aft` | survival time, `exp(margin)` |
| `rank:pairwise`, `rank:ndcg`, `rank:map` | score |

`base_score` is applied exactly as XGBoost does, including the per-output `base_score` vector that 3.x stores.

## LightGBM objectives

| Objective | Output |
|---|---|
| `regression` (L2), `regression_l1`, `huber`, `fair`, `quantile`, `mape` | identity |
| `regression` with `reg_sqrt=true` | squared back to the label scale |
| `binary`, `cross_entropy` | sigmoid probability |
| `cross_entropy_lambda` | `log1p(exp(margin))` |
| `multiclass` | softmax probability per class |
| `multiclassova` | sigmoid probability per class |
| `poisson`, `gamma`, `tweedie` | `exp(margin)` |
| `lambdarank`, `rank_xendcg` | score |

Random-forest models (`boosting=rf`) are averaged over iterations, as LightGBM does. With `rawScore: true` they are summed, which also matches LightGBM.

## Not supported

Each of these fails at load time with a message that names the problem:

| Model | Message |
|---|---|
| XGBoost `gblinear` | `unsupported XGBoost booster 'gblinear' (only tree boosters are supported)` |
| XGBoost multi-output trees (`multi_strategy="multi_output_tree"`) | `XGBoost multi-output trees (multi_strategy=multi_output_tree) are not supported` |
| LightGBM linear trees (`linear_tree=True`) | `LightGBM linear trees (linear_tree=true) are not supported` |
| LightGBM `dump_model()` JSON | `this looks like a LightGBM JSON dump (dump_model()); save the model with booster.save_model('model.txt') …` |

Not implemented yet: SHAP contributions (`pred_contribs` / `pred_interactions`). CatBoost and scikit-learn's own tree ensembles are not supported.

## Precision

| | Agreement with Python |
|---|---|
| XGBoost | to about `1e-7`. XGBoost works in float32 internally, and the last digit can differ. |
| LightGBM | exact. Both accumulate in float64. |

The [example app](#example-app) shows the agreement on its parity screen: a maximum difference of `1.7e-7` for XGBoost and `0` for LightGBM.

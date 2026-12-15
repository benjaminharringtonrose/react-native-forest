---
title: Introduction
group: Getting started
---

# Introduction

react-native-forest runs **XGBoost** and **LightGBM** models inside a React Native app. It loads the model files your data scientists already export, and evaluates them in C++ through JSI. There is no bridge, no server round trip and no conversion step.

A lot of production machine learning is tabular: fraud and risk scores, churn and propensity models, ranking, pricing and triage. Those models are almost always gradient-boosted trees. To score them in a React Native app, teams usually call a server for every score, port the model to JavaScript by hand, or convert it to ONNX and run it with [ONNX Runtime](#compared-with-onnx).

```ts
import { loadModel } from 'react-native-forest';

const model = loadModel(modelJson); // booster.save_model("model.json")
const [pFraud] = model.predictOne({ amount: 129.5, hour: 23, country_risk: 0.7 });
```

## Why use it

- **The same numbers as Python.** Predictions match `Booster.predict()` from the Python packages. That covers probabilities, raw margins and leaf indices, and also missing values, categorical splits, DART and random forests. CI checks this against freshly trained models.
- **Fast.** It is faster than XGBoost's and LightGBM's own C++ predictors on a single thread, and more than 10× faster than calling XGBoost from Python one row at a time. Typed-array input is read in place without a copy. See [Performance](#performance).
- **Small.** About 2,800 lines of C++ with no dependencies. It has its own JSON/UBJSON parser and does not link libxgboost or liblightgbm.
- **Offline and private.** Scores are computed on the device, so they work without a network and the features never leave the phone.
- **Async when you need it.** `loadModelAsync` and `predictAsync` do their work on a background thread and keep the JS thread free.

ONNX Runtime is the main alternative. [Compared with ONNX Runtime](#compared-with-onnx) measures both on accuracy, speed and size, and lists where each one is the better fit.

## What you can run

| | XGBoost | LightGBM |
|---|---|---|
| Model files | JSON and UBJSON from 1.x to 3.x | text model (`save_model`) |
| Boosters | `gbtree`, `dart`, random forests | `gbdt`, `dart`, `goss`, `rf` |
| Tasks | regression, binary and multiclass classification, ranking, count, survival | regression, binary and multiclass classification, ranking, count |

The full list of objectives and options is in [Supported models](#supported-models).

## Where to go next

1. [Installation](#installation): add the package to your app.
2. [Quick start](#quick-start): load a model and score a row in five minutes.
3. [Exporting models](#exporting-models): what to ask your data science team for.
4. [Example app](#example-app): a complete app with live scoring, parity checks and a benchmark.

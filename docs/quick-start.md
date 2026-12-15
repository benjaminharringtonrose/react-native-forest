---
title: Quick start
group: Getting started
---

# Quick start

This page goes from a trained model to a prediction in a React Native screen.

## 1. Export the model

In Python, save the trained booster in its native format:

```python
# XGBoost
booster.save_model("churn.json")        # or clf.get_booster().save_model(...)

# LightGBM
booster.save_model("churn.txt")         # or clf.booster_.save_model(...)
```

[Exporting models](#exporting-models) covers UBJSON, scikit-learn wrappers and feature names.

## 2. Get the model into the app

The simplest way is to ship the file contents as a string in a module:

```ts
// models/churn.ts
export default `{"learner": ... }`; // the contents of churn.json
```

For anything bigger than a few hundred kilobytes, or a model you want to update without an app release, download it at runtime and load it from a file. See [Loading models](#loading-models).

## 3. Load it once

```ts
import { loadModelAsync, type ForestModel } from 'react-native-forest';
import churnModel from './models/churn';

let model: Promise<ForestModel> | undefined;

export function getChurnModel() {
  model ??= loadModelAsync(churnModel); // parsed on a background thread
  return model;
}
```

Models are immutable once loaded, and safe to share across your app and across threads. Load each one once and reuse it.

## 4. Predict

```tsx
import { useEffect, useState } from 'react';
import { Text } from 'react-native';
import { getChurnModel } from './churn';

export function ChurnScore({ customer }: { customer: Customer }) {
  const [p, setP] = useState<number>();

  useEffect(() => {
    getChurnModel().then((model) => {
      const [probability] = model.predictOne({
        tenure_months: customer.tenureMonths,
        monthly_spend: customer.monthlySpend,
        support_tickets_90d: customer.ticketCount,
        last_login_days: customer.daysSinceLogin ?? null, // null = missing
      });
      setP(probability);
    });
  }, [customer]);

  return <Text>{p === undefined ? '…' : `${(p * 100).toFixed(1)}% churn risk`}</Text>;
}
```

A single-row prediction takes microseconds, so calling it on every render or keystroke is fine.

## 5. Check the numbers

Score a handful of rows in Python and in the app, and compare them. They should agree to float32 precision for XGBoost, usually a relative difference around 1e-7, which is the float32 rounding inside XGBoost itself. For LightGBM they should be identical, apart from the occasional last-bit difference. The [example app](#example-app) has a parity screen that does this for you.

## Next

- [Predicting](#predicting): batches, typed arrays, outputs per objective, options.
- [Missing and categorical values](#missing-and-categorical): how to encode inputs so they match training.
- [Async and threads](#async-and-threads): keeping the JS thread free for large batches.

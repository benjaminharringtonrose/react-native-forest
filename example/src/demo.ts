/**
 * Everything the example app does with react-native-forest, kept free of UI
 * code so it reads as a usage guide (and can be tested outside React Native).
 */
import {
  loadModelAsync,
  nativeVersion,
  type ForestModel,
} from 'react-native-forest';

import creditRiskModel from './models/creditRiskModel';
import irisModel from './models/irisModel';
import { reference } from './models/reference';

export type CreditApplication = {
  age: number;
  income_k: number;
  debt_to_income: number;
  credit_utilization: number;
  late_payments_12m: number;
  /** null = unknown; the model routes it down the learned "missing" branch. */
  years_employed: number | null;
  open_accounts: number;
};

export type IrisMeasurements = {
  sepal_length: number;
  sepal_width: number;
  petal_length: number;
  petal_width: number;
};

// Hermes provides the standard high-resolution clock; React Native's type
// definitions just don't declare it.
declare const performance: { now(): number };

/** Milliseconds from a monotonic clock. */
export function now(): number {
  return performance.now();
}

export const IRIS_SPECIES = ['setosa', 'versicolor', 'virginica'] as const;

export type Models = {
  creditRisk: ForestModel; // XGBoost, binary:logistic
  iris: ForestModel; // LightGBM, multiclass
};

/** Parses both bundled models on a background thread. */
export async function loadDemoModels(): Promise<Models> {
  const [creditRisk, iris] = await Promise.all([
    loadModelAsync(creditRiskModel),
    loadModelAsync(irisModel),
  ]);
  return { creditRisk, iris };
}

export function runtimeVersion(): string {
  return nativeVersion();
}

/** Measures a call in microseconds. */
function timed<T>(fn: () => T): { value: T; micros: number } {
  const start = now();
  const value = fn();
  return { value, micros: (now() - start) * 1000 };
}

/** Probability of default for one application, keyed by feature name. */
export function scoreApplication(model: ForestModel, app: CreditApplication) {
  const { value, micros } = timed(() => model.predictOne(app)[0]);
  return { probability: value, micros };
}

/** Class probabilities for one flower (feature order = model order). */
export function classifyIris(model: ForestModel, m: IrisMeasurements) {
  const { value, micros } = timed(() =>
    model.predictOne([
      m.sepal_length,
      m.sepal_width,
      m.petal_length,
      m.petal_width,
    ]),
  );
  return { probabilities: value, micros };
}

export type ParityResult = {
  name: string;
  rows: number;
  maxAbsDiff: number;
  passed: boolean;
};

/**
 * Re-predicts rows that were scored in Python by xgboost / lightgbm when the
 * models were trained, and reports the largest difference.
 */
export function checkParity(models: Models): ParityResult[] {
  const results: ParityResult[] = [];

  const credit = reference.creditRisk;
  const creditOut = models.creditRisk.predict(
    credit.rows as unknown as (number | null)[][],
  );
  let creditDiff = 0;
  credit.predictions.forEach((want, i) => {
    creditDiff = Math.max(creditDiff, Math.abs(creditOut[i] - want));
  });
  // XGBoost computes in float32, so agreement is to ~1e-6.
  results.push({
    name: 'XGBoost credit risk',
    rows: credit.rows.length,
    maxAbsDiff: creditDiff,
    passed: creditDiff < 1e-5,
  });

  const iris = reference.iris;
  const irisOut = models.iris.predictRows(iris.rows as unknown as number[][]);
  let irisDiff = 0;
  iris.predictions.forEach((want, i) => {
    want.forEach((p, k) => {
      irisDiff = Math.max(irisDiff, Math.abs(irisOut[i][k] - p));
    });
  });
  results.push({
    name: 'LightGBM iris',
    rows: iris.rows.length,
    maxAbsDiff: irisDiff,
    passed: irisDiff < 1e-9,
  });

  return results;
}

export type BenchmarkResult = {
  rows: number;
  batchMs: number;
  microsPerRow: number;
  singleRowMicros: number;
};

/** Random applications as a row-major Float64Array (NaN = missing). */
function randomApplications(rows: number, numFeatures: number): Float64Array {
  const x = new Float64Array(rows * numFeatures);
  for (let r = 0; r < rows; r++) {
    const o = r * numFeatures;
    x[o] = 21 + Math.random() * 54; // age
    x[o + 1] = 20 + Math.random() * 120; // income_k
    x[o + 2] = Math.random() * 0.9; // debt_to_income
    x[o + 3] = Math.random(); // credit_utilization
    x[o + 4] = Math.floor(Math.random() * 5); // late_payments_12m
    x[o + 5] = Math.random() < 0.1 ? NaN : Math.random() * 20; // years_employed
    x[o + 6] = Math.floor(Math.random() * 16); // open_accounts
  }
  return x;
}

/**
 * Scores a batch off the JS thread (predictAsync), then times single-row
 * calls on the JS thread, the path a UI uses for live scoring.
 */
export async function runBenchmark(
  model: ForestModel,
  rows = 100_000,
): Promise<BenchmarkResult> {
  const x = randomApplications(rows, model.numFeatures);
  const start = now();
  const out = await model.predictAsync(x, { numThreads: 1 });
  const batchMs = now() - start;
  if (out.length !== rows) throw new Error('unexpected output size');

  const singles = 2000;
  const one = x.subarray(0, model.numFeatures);
  const t0 = now();
  for (let i = 0; i < singles; i++) model.predict(one);
  const singleRowMicros = ((now() - t0) * 1000) / singles;

  return {
    rows,
    batchMs,
    microsPerRow: (batchMs * 1000) / rows,
    singleRowMicros,
  };
}

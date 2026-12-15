import type {
  FeatureRecord,
  FeatureRow,
  ModelFormat,
  NativeForestModel,
  PredictInput,
  PredictOptions,
} from './types';

function isTyped(input: PredictInput): input is Float32Array | Float64Array {
  return input instanceof Float64Array || input instanceof Float32Array;
}

/**
 * A loaded XGBoost or LightGBM model. Prediction runs in C++ over JSI.
 *
 * Models hold native memory until garbage collected; call `dispose()` to free
 * it early (for example when swapping models).
 */
export class ForestModel {
  /** Library the model was trained with. */
  readonly format: ModelFormat;
  /** Objective, e.g. `binary:logistic` or `multiclass`. */
  readonly objective: string;
  /** Number of input features each row must have. */
  readonly numFeatures: number;
  /** Raw outputs per row: the number of classes for multiclass models, else 1. */
  readonly numOutputs: number;
  readonly numTrees: number;
  readonly numIterations: number;
  /** Feature names stored in the model (may be empty). */
  readonly featureNames: readonly string[];

  private readonly native: NativeForestModel;
  private featureIndex: Map<string, number> | undefined;

  constructor(native: NativeForestModel) {
    this.native = native;
    this.format = native.format;
    this.objective = native.objective;
    this.numFeatures = native.numFeatures;
    this.numOutputs = native.numOutputs;
    this.numTrees = native.numTrees;
    this.numIterations = native.numIterations;
    this.featureNames = Object.freeze(native.featureNames.slice());
  }

  /** Approximate native memory held by the model, in bytes. */
  get memoryUsage(): number {
    return this.native.isDisposed ? 0 : this.native.memoryUsage;
  }

  get isDisposed(): boolean {
    return this.native.isDisposed;
  }

  /**
   * Predicts a batch. Returns a flat, row-major `Float64Array`:
   * `rows * outputs` values, where `outputs` is `numOutputs` (or 1 for
   * XGBoost `multi:softmax`, which returns class indices).
   *
   * Values match `Booster.predict()` in the Python packages: probabilities
   * for classifiers, the transformed target for regression.
   */
  predict(input: PredictInput, options?: PredictOptions): Float64Array {
    return this.native.predict(input, options);
  }

  /** Same as `predict()`, computed on a background thread. The input is copied. */
  predictAsync(input: PredictInput, options?: PredictOptions): Promise<Float64Array> {
    return this.native.predictAsync(input, options);
  }

  /**
   * Predicts a single row and returns its outputs: `[value]` for regression
   * and binary models, one probability per class for multiclass models.
   */
  predictOne(
    row: FeatureRow | Float32Array | Float64Array | FeatureRecord,
    options?: PredictOptions
  ): number[] {
    const features =
      Array.isArray(row) || row instanceof Float64Array || row instanceof Float32Array
        ? (row as FeatureRow | Float32Array | Float64Array)
        : this.toRow(row as FeatureRecord);
    return Array.from(this.native.predict(features, options));
  }

  /**
   * Predicts a batch and splits the result into one array per row.
   * Convenient for small batches; use `predict()` for large ones.
   */
  predictRows(input: PredictInput, options?: PredictOptions): number[][] {
    const out = this.native.predict(input, options);
    return splitRows(out, this.countRows(input));
  }

  /**
   * Index of the leaf reached in every tree, per row (flat, row-major): XGBoost
   * node ids / LightGBM leaf indices, like `pred_leaf=True`. Useful as
   * features for downstream models.
   */
  predictLeaf(input: PredictInput, options?: PredictOptions): Float64Array {
    return this.native.predictLeaf(input, options);
  }

  predictLeafAsync(input: PredictInput, options?: PredictOptions): Promise<Float64Array> {
    return this.native.predictLeafAsync(input, options);
  }

  /**
   * Builds a feature row from a record keyed by feature name. Features that
   * are absent from the record are treated as missing. Throws on names the
   * model does not know, which usually indicates a typo or schema drift.
   */
  toRow(record: FeatureRecord): Float64Array {
    if (this.featureNames.length === 0) {
      throw new Error('[react-native-forest] this model has no feature names; pass an array instead');
    }
    if (!this.featureIndex) {
      this.featureIndex = new Map(this.featureNames.map((name, i) => [name, i]));
    }
    const row = new Float64Array(this.numFeatures).fill(NaN);
    for (const key of Object.keys(record)) {
      const i = this.featureIndex.get(key);
      if (i === undefined) {
        throw new Error(`[react-native-forest] unknown feature '${key}'`);
      }
      const v = record[key];
      row[i] = v === null || v === undefined ? NaN : v;
    }
    return row;
  }

  /** Builds a row-major matrix from records, ready for `predict()`. */
  toMatrix(records: ReadonlyArray<FeatureRecord>): Float64Array {
    const m = new Float64Array(records.length * this.numFeatures);
    records.forEach((r, i) => m.set(this.toRow(r), i * this.numFeatures));
    return m;
  }

  /** Frees the native model. Further calls to predict() throw. */
  dispose(): void {
    this.native.dispose();
  }

  private countRows(input: PredictInput): number {
    if (isTyped(input)) return input.length / this.numFeatures;
    if (input.length === 0) return 0;
    return Array.isArray(input[0]) ? input.length : 1;
  }
}

/** Splits a flat row-major result into `rows` arrays. */
export function splitRows(flat: ArrayLike<number>, rows: number): number[][] {
  const out: number[][] = [];
  if (rows === 0) return out;
  const width = flat.length / rows;
  for (let r = 0; r < rows; r++) {
    out.push(Array.prototype.slice.call(flat, r * width, (r + 1) * width) as number[]);
  }
  return out;
}

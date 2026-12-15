/** Library a model was trained with. */
export type ModelFormat = 'xgboost' | 'lightgbm';

/**
 * Optional hint for the model loader. Without one the format is detected from
 * the data: XGBoost JSON, XGBoost UBJSON (`.ubj`) or LightGBM text (`.txt`).
 */
export type FormatHint = ModelFormat | 'json' | 'ubj' | 'txt';

/** A model to load: file contents as text, or raw bytes. */
export type ModelSource = string | ArrayBuffer | Uint8Array;

/** A missing feature value: treated exactly like NaN in XGBoost/LightGBM. */
export type Missing = null | undefined;

/** One row of features, in the model's feature order. */
export type FeatureRow = ReadonlyArray<number | Missing>;

/** A record of features keyed by the model's feature names. */
export type FeatureRecord = Readonly<Record<string, number | Missing>>;

/**
 * Model input.
 *
 * - `Float32Array` / `Float64Array`: row-major matrix of
 *   `rows * numFeatures` values. Read in place with no copy: the fastest
 *   option for batches. Use NaN for missing values.
 * - `number[]`: a single row.
 * - `number[][]`: one array per row.
 */
export type PredictInput = Float32Array | Float64Array | FeatureRow | ReadonlyArray<FeatureRow>;

export interface PredictOptions {
  /**
   * Return untransformed margins (XGBoost `output_margin=True`, LightGBM
   * `raw_score=True`) instead of probabilities / predictions.
   */
  rawScore?: boolean;
  /** First boosting iteration to use (default 0). */
  iterationBegin?: number;
  /**
   * One past the last boosting iteration to use, like XGBoost's
   * `iteration_range` end. In LightGBM terms, `num_iteration` is
   * `iterationEnd - iterationBegin`. Default: all.
   */
  iterationEnd?: number;
  /**
   * Threads used for a batch. 1 = run on the calling thread; 0 (default) =
   * decide from the batch size (small batches always run inline).
   */
  numThreads?: number;
}

/** The raw object installed by the native module at `globalThis.__forest`. */
export interface NativeForestModel {
  readonly format: ModelFormat;
  readonly objective: string;
  readonly numFeatures: number;
  readonly numOutputs: number;
  readonly numTrees: number;
  readonly numIterations: number;
  readonly treesPerIteration: number;
  readonly featureNames: string[];
  readonly memoryUsage: number;
  readonly isDisposed: boolean;
  predict(input: PredictInput, options?: PredictOptions): Float64Array;
  predictLeaf(input: PredictInput, options?: PredictOptions): Float64Array;
  predictAsync(input: PredictInput, options?: PredictOptions): Promise<Float64Array>;
  predictLeafAsync(input: PredictInput, options?: PredictOptions): Promise<Float64Array>;
  dispose(): void;
}

export interface NativeForest {
  readonly version: string;
  loadModel(source: ModelSource, format?: FormatHint): NativeForestModel;
  loadModelAsync(source: ModelSource, format?: FormatHint): Promise<NativeForestModel>;
  loadModelFromFile(path: string, format?: FormatHint): NativeForestModel;
  loadModelFromFileAsync(path: string, format?: FormatHint): Promise<NativeForestModel>;
}

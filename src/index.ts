import { ForestModel } from './ForestModel';
import type { FormatHint, ModelSource, NativeForest } from './types';

export { ForestModel, splitRows } from './ForestModel';
export type {
  FeatureRecord,
  FeatureRow,
  FormatHint,
  Missing,
  ModelFormat,
  ModelSource,
  PredictInput,
  PredictOptions,
} from './types';

declare global {
  // eslint-disable-next-line no-var
  var __forest: NativeForest | undefined;
}

let cached: NativeForest | undefined;

function forest(): NativeForest {
  if (cached) return cached;
  if (!globalThis.__forest) {
    // Loaded lazily so this module can be imported where the native module
    // is unavailable (tests, web) without throwing at import time.
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const NativeForestModule = require('./NativeForest').default as { install(): boolean };
    if (!NativeForestModule.install() || !globalThis.__forest) {
      throw new Error('[react-native-forest] failed to install the JSI bindings');
    }
  }
  cached = globalThis.__forest as NativeForest;
  return cached;
}

/**
 * Loads a model synchronously from its serialized form:
 *
 * - XGBoost: `booster.save_model("model.json")` (JSON) or `"model.ubj"` (UBJSON)
 * - LightGBM: `booster.save_model("model.txt")` (text)
 *
 * Parsing a large model blocks the JS thread; prefer `loadModelAsync` for
 * models larger than a few hundred kilobytes.
 */
export function loadModel(source: ModelSource, format?: FormatHint): ForestModel {
  return new ForestModel(forest().loadModel(source, format));
}

/** Like `loadModel`, but parses on a background thread. */
export async function loadModelAsync(source: ModelSource, format?: FormatHint): Promise<ForestModel> {
  return new ForestModel(await forest().loadModelAsync(source, format));
}

/**
 * Loads a model from a file on the device (an absolute path or `file://` URL),
 * e.g. one downloaded into the app's documents directory. The file is read
 * natively and never crosses into JS.
 */
export function loadModelFromFile(path: string, format?: FormatHint): ForestModel {
  return new ForestModel(forest().loadModelFromFile(path, format));
}

/** Like `loadModelFromFile`, but reads and parses on a background thread. */
export async function loadModelFromFileAsync(path: string, format?: FormatHint): Promise<ForestModel> {
  return new ForestModel(await forest().loadModelFromFileAsync(path, format));
}

/** Version of the native runtime. */
export function nativeVersion(): string {
  return forest().version;
}

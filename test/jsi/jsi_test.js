// JSI binding tests, run inside Hermes by jsi_host (see CMakeLists.txt).
'use strict';

var failures = 0;
var checks = 0;
globalThis.__testFailures = 0;

function check(cond, msg) {
  checks++;
  if (!cond) {
    failures++;
    globalThis.__testFailures = failures;
    print('  FAIL: ' + msg);
  }
}

function throws(fn, pattern, msg) {
  try {
    fn();
  } catch (e) {
    check(pattern.test(String(e && e.message)), msg + ' (message was: ' + (e && e.message) + ')');
    return;
  }
  check(false, msg + ' (did not throw)');
}

function closeTo(a, b, fmt) {
  if (b === null) return Number.isNaN(a);
  var rtol = fmt === 'xgboost' ? 2e-5 : 1e-9;
  var atol = fmt === 'xgboost' ? 2e-6 : 1e-12;
  return Math.abs(a - b) <= atol + rtol * Math.abs(b);
}

function flat(rows) {
  var out = [];
  rows.forEach(function (r) { r.forEach(function (v) { out.push(v); }); });
  return out;
}

function compare(name, got, want, fmt, exact) {
  check(got.length === want.length, name + ': length ' + got.length + ' != ' + want.length);
  var bad = 0;
  for (var i = 0; i < want.length; i++) {
    if (exact ? got[i] !== want[i] : !closeTo(got[i], want[i], fmt)) bad++;
  }
  check(bad === 0, name + ': ' + bad + ' mismatches');
}

function toMatrix(rows, Ctor) {
  var nf = rows[0].length;
  var m = new Ctor(rows.length * nf);
  rows.forEach(function (r, i) {
    r.forEach(function (v, j) { m[i * nf + j] = v === null ? NaN : v; });
  });
  return m;
}

var forest = globalThis.__forest;
var CASES = [
  'xgb_binary', 'xgb_binary_ubj', 'xgb_multi_softprob', 'xgb_multi_softmax', 'xgb_categorical',
  'xgb_dart', 'xgb_iteration_limit', 'lgb_binary', 'lgb_multiclass', 'lgb_categorical',
  'lgb_zero_as_missing', 'lgb_rf', 'lgb_iteration_limit',
];

function loadCase(name) {
  var c = JSON.parse(readText(FIXTURES + '/' + name + '.expected.json'));
  var path = FIXTURES + '/' + c.model;
  c.path = path;
  c.opts = c.iterations ? { iterationEnd: c.iterations } : undefined;
  return c;
}

// ---------------------------------------------------------------------------
// Synchronous API
// ---------------------------------------------------------------------------
print('sync api');
check(typeof forest === 'object', '__forest installed');
check(typeof forest.version === 'string', 'version');

CASES.forEach(function (name) {
  var c = loadCase(name);
  var model = /\.ubj$/.test(c.model) ? forest.loadModel(readBytes(c.path)) : forest.loadModel(readText(c.path));
  var fmt = c.format;
  check(model.format === fmt, name + ' format');
  check(model.numFeatures === c.input[0].length, name + ' numFeatures');
  check(model.numTrees > 0 && model.numIterations > 0, name + ' tree counts');
  check(model.memoryUsage > 0, name + ' memoryUsage');
  check(Object.keys(model).indexOf('predict') >= 0, name + ' property names');
  var want = flat(c.predict);
  var wantRaw = flat(c.raw);
  var wantLeaf = flat(c.leaf);

  compare(name + ' Float64Array', model.predict(toMatrix(c.input, Float64Array), c.opts), want, fmt);
  if (fmt === 'xgboost') {
    compare(name + ' Float32Array', model.predict(toMatrix(c.input, Float32Array), c.opts), want, fmt);
  }
  compare(name + ' number[][]', model.predict(c.input, c.opts), want, fmt);
  var raw = model.predict(c.input, Object.assign({ rawScore: true }, c.opts || {}));
  compare(name + ' rawScore', raw, wantRaw, fmt);
  compare(name + ' predictLeaf', model.predictLeaf(c.input, c.opts), wantLeaf, fmt, true);
  compare(name + ' threads', model.predict(c.input, Object.assign({ numThreads: 3 }, c.opts || {})), want, fmt);

  // A single row as number[] (null = missing).
  var perRow = want.length / c.input.length;
  compare(name + ' single row', model.predict(c.input[7], c.opts), want.slice(7 * perRow, 8 * perRow), fmt);

  // A typed-array view with a non-zero byte offset.
  var nf = model.numFeatures;
  var big = new Float64Array((c.input.length + 2) * nf);
  big.set(toMatrix(c.input, Float64Array), 2 * nf);
  compare(name + ' offset view', model.predict(big.subarray(2 * nf), c.opts), want, fmt);

  // loadModelFromFile gives the same model.
  var fromFile = forest.loadModelFromFile(c.path);
  compare(name + ' loadModelFromFile', fromFile.predict(c.input, c.opts), want, fmt);
  // Uint8Array source.
  var fromBytes = forest.loadModel(new Uint8Array(readBytes(c.path)));
  compare(name + ' Uint8Array source', fromBytes.predict(c.input, c.opts), want, fmt);
});

// ---------------------------------------------------------------------------
// Errors and lifecycle
// ---------------------------------------------------------------------------
print('errors');
var c0 = loadCase('lgb_binary');
var m0 = forest.loadModel(readText(c0.path));
throws(function () { forest.loadModel('not a model'); }, /unrecognized model format/, 'garbage model');
throws(function () { forest.loadModel(42); }, /must be a string/, 'bad source type');
throws(function () { forest.loadModelFromFile('/nonexistent/model.json'); }, /could not open/, 'missing file');
throws(function () { m0.predict([1, 2, 3]); }, /expects 6/, 'short row');
throws(function () { m0.predict(new Float64Array(7)); }, /not a multiple/, 'ragged typed array');
throws(function () { m0.predict(new Int32Array(6)); }, /Float32Array or Float64Array/, 'int typed array');
throws(function () { m0.predict([[1, 2, 3, 4, 5, 6], 'x']); }, /row 1 is not an array/, 'bad row');
throws(function () { m0.predict([1, 2, 3, 4, 5, 'x']); }, /must be numbers/, 'bad cell');
throws(function () { m0.predict([1, 2, 3, 4, 5, 6], { rawScore: 'yes' }); }, /rawScore/, 'bad option');
throws(function () { m0.predict(); }, /requires an input/, 'no input');
throws(function () { m0.numFeatures = 3; }, /read-only/, 'read-only');
check(m0.predict([]).length === 0, 'empty batch');
check(m0.predict(new Float64Array(0)).length === 0, 'empty typed batch');
var undefRow = m0.predict([undefined, null, NaN, 0, 1, 2]);
check(undefRow.length === 1 && undefRow[0] > 0 && undefRow[0] < 1, 'missing values accepted');
m0.dispose();
check(m0.isDisposed === true, 'isDisposed');
throws(function () { m0.predict([1, 2, 3, 4, 5, 6]); }, /disposed/, 'predict after dispose');
check(m0.numFeatures === undefined, 'metadata after dispose');
m0.dispose(); // idempotent

// ---------------------------------------------------------------------------
// Async API
// ---------------------------------------------------------------------------
print('async api');
var asyncTests = [];

CASES.forEach(function (name) {
  var c = loadCase(name);
  var src = /\.ubj$/.test(c.model) ? readBytes(c.path) : readText(c.path);
  asyncTests.push(
    forest.loadModelAsync(src).then(function (model) {
      var input = toMatrix(c.input, Float64Array);
      var p = model.predictAsync(input, c.opts);
      // Mutating the input after the call must not affect the result.
      input.fill(1e9);
      return p.then(function (out) {
        compare(name + ' predictAsync', out, flat(c.predict), c.format);
        return model.predictLeafAsync(c.input, c.opts);
      }).then(function (leaf) {
        compare(name + ' predictLeafAsync', leaf, flat(c.leaf), c.format, true);
        // Disposing while a prediction is in flight is safe.
        var inflight = model.predictAsync(c.input, c.opts);
        model.dispose();
        return inflight;
      }).then(function (out) {
        compare(name + ' predictAsync after dispose', out, flat(c.predict), c.format);
      });
    })
  );
  asyncTests.push(forest.loadModelFromFileAsync(c.path).then(function (model) {
    check(model.numTrees > 0, name + ' loadModelFromFileAsync');
  }));
});

asyncTests.push(forest.loadModelAsync('garbage').then(
  function () { check(false, 'loadModelAsync(garbage) should reject'); },
  function (e) { check(/unrecognized model format/.test(e.message), 'loadModelAsync rejects: ' + e.message); }
));
asyncTests.push(forest.loadModelFromFileAsync('/nope.txt').then(
  function () { check(false, 'loadModelFromFileAsync(missing) should reject'); },
  function (e) { check(e instanceof Error && /could not open/.test(e.message), 'loadModelFromFileAsync rejects'); }
));

// ---------------------------------------------------------------------------
// TypeScript wrapper (lib/commonjs), running on the real bindings.
// ---------------------------------------------------------------------------
var moduleCache = {};
function requireLib(name) {
  if (name === './ForestModel' || name === './ForestModel.js') {
    if (!moduleCache.ForestModel) moduleCache.ForestModel = evalModule(LIB + '/ForestModel.js', requireLib);
    return moduleCache.ForestModel;
  }
  if (name === './NativeForest' || name === './NativeForest.js') throw new Error('native module should not be needed');
  throw new Error('unexpected require(' + name + ')');
}

print('typescript wrapper');
var api = evalModule(LIB + '/index.js', requireLib);
(function () {
  var c = loadCase('xgb_multi_softprob');
  var model = api.loadModel(readText(c.path));
  check(model instanceof api.ForestModel, 'ForestModel instance');
  check(model.numOutputs === 3 && model.objective === 'multi:softprob', 'metadata');
  check(model.featureNames.length === 6 && model.featureNames[0] === 'f0', 'featureNames');
  var rows = model.predictRows(c.input);
  check(rows.length === c.input.length && rows[0].length === 3, 'predictRows shape');
  compare('predictRows', flat(rows), flat(c.predict), 'xgboost');
  var one = model.predictOne(c.input[3]);
  compare('predictOne(array)', one, c.predict[3], 'xgboost');
  var record = {};
  c.input[3].forEach(function (v, i) { if (v !== null) record['f' + i] = v; });
  compare('predictOne(record)', model.predictOne(record), c.predict[3], 'xgboost');
  compare('toMatrix', model.predict(model.toMatrix([record, record])), c.predict[3].concat(c.predict[3]), 'xgboost');
  throws(function () { model.toRow({ nope: 1 }); }, /unknown feature 'nope'/, 'toRow unknown feature');
  check(api.splitRows(new Float64Array([1, 2, 3, 4]), 2)[1][1] === 4, 'splitRows');
  check(model.memoryUsage > 0, 'memoryUsage');
  model.dispose();
  check(model.isDisposed && model.memoryUsage === 0, 'dispose');

  var lgbCase = loadCase('lgb_binary');
  asyncTests.push(api.loadModelAsync(readText(lgbCase.path)).then(function (m) {
    return m.predictAsync(lgbCase.input).then(function (out) {
      compare('wrapper predictAsync', out, flat(lgbCase.predict), 'lightgbm');
    });
  }));
  asyncTests.push(api.loadModelFromFileAsync(lgbCase.path).then(function (m) {
    check(m.format === 'lightgbm', 'wrapper loadModelFromFileAsync');
  }));
})();

Promise.all(asyncTests).then(
  function () {
    print(checks + ' checks, ' + failures + ' failures');
    globalThis.__testsDone = true;
  },
  function (e) {
    failures++;
    globalThis.__testFailures = failures;
    print('  FAIL: unhandled rejection ' + (e && e.stack || e));
    globalThis.__testsDone = true;
  }
);

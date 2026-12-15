// Runs the example app's logic (example/src/demo.ts, compiled to CommonJS in
// build/example-js) inside Hermes with the real bindings: loads the bundled
// models, runs the on-device parity check and the benchmark.
'use strict';

globalThis.__testFailures = 0;
function check(cond, msg) {
  print((cond ? '  ok   ' : '  FAIL ') + msg);
  if (!cond) globalThis.__testFailures++;
}

// Minimal CommonJS loader over evalModule().
var OUT = LIB; // build/example-js
var cache = {};
function dirname(p) { return p.slice(0, p.lastIndexOf('/')); }
function normalize(p) {
  var out = [];
  p.split('/').forEach(function (seg) {
    if (seg === '..') out.pop();
    else if (seg !== '.' && seg !== '') out.push(seg);
  });
  return (p[0] === '/' ? '/' : '') + out.join('/');
}
function load(file) {
  if (cache[file]) return cache[file];
  var mod = evalModule(file, function (name) {
    if (name === 'react-native-forest') return load(OUT + '/src/index.js');
    if (name === './NativeForest') throw new Error('native module should not be needed');
    return load(normalize(dirname(file) + '/' + name) + '.js');
  });
  cache[file] = mod;
  return mod;
}

var demo = load(OUT + '/example/src/demo.js');
print('example app logic');
demo.loadDemoModels().then(function (models) {
  check(models.creditRisk.format === 'xgboost' && models.creditRisk.numTrees === 150, 'credit model loaded (XGBoost, 150 trees)');
  check(models.iris.format === 'lightgbm' && models.iris.numOutputs === 3, 'iris model loaded (LightGBM, 3 classes)');
  check(models.creditRisk.featureNames.join() ===
    'age,income_k,debt_to_income,credit_utilization,late_payments_12m,years_employed,open_accounts', 'feature names');

  var app = { age: 34, income_k: 58, debt_to_income: 0.35, credit_utilization: 0.45, late_payments_12m: 1, years_employed: 4, open_accounts: 6 };
  var s = demo.scoreApplication(models.creditRisk, app);
  check(s.probability > 0 && s.probability < 1, 'scoreApplication: p=' + s.probability.toFixed(4) + ' in ' + s.micros.toFixed(1) + ' µs');
  var risky = Object.assign({}, app, { late_payments_12m: 6, credit_utilization: 0.95, debt_to_income: 0.9 });
  check(demo.scoreApplication(models.creditRisk, risky).probability > s.probability, 'riskier application scores higher');
  var unknown = demo.scoreApplication(models.creditRisk, Object.assign({}, app, { years_employed: null }));
  check(unknown.probability > 0 && unknown.probability < 1, 'unknown employment (null) scores: p=' + unknown.probability.toFixed(4));

  var iris = demo.classifyIris(models.iris, { sepal_length: 5.0, sepal_width: 3.4, petal_length: 1.5, petal_width: 0.2 });
  var sum = iris.probabilities.reduce(function (a, b) { return a + b; }, 0);
  check(Math.abs(sum - 1) < 1e-9 && iris.probabilities[0] > 0.9, 'setosa classified: ' + iris.probabilities.map(function (p) { return p.toFixed(3); }).join(' '));

  demo.checkParity(models).forEach(function (r) {
    check(r.passed, 'parity ' + r.name + ': ' + r.rows + ' rows, max diff ' + r.maxAbsDiff.toExponential(2));
  });

  return demo.runBenchmark(models.creditRisk, 20000).then(function (b) {
    check(b.rows === 20000 && b.batchMs > 0, 'benchmark: ' + b.batchMs.toFixed(1) + ' ms batch, ' +
      b.microsPerRow.toFixed(2) + ' µs/row, single row ' + b.singleRowMicros.toFixed(1) + ' µs');
  });
}).then(function () {
  print(globalThis.__testFailures === 0 ? 'example: all checks passed' : 'example: ' + globalThis.__testFailures + ' failures');
  globalThis.__testsDone = true;
}, function (e) {
  check(false, 'unexpected error: ' + (e && e.stack || e));
  globalThis.__testsDone = true;
});

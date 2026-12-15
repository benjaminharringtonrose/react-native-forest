/**
 * react-native-forest example: XGBoost and LightGBM models running on
 * device over JSI.
 */
import React, { useEffect, useMemo, useState } from 'react';
import {
  ActivityIndicator,
  ScrollView,
  StatusBar,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { SafeAreaProvider, SafeAreaView } from 'react-native-safe-area-context';

import {
  Button,
  Card,
  Chip,
  ProbabilityBar,
  Stat,
  Stepper,
  colors,
} from './src/components/ui';
import {
  IRIS_SPECIES,
  checkParity,
  classifyIris,
  loadDemoModels,
  now,
  runBenchmark,
  runtimeVersion,
  scoreApplication,
  type BenchmarkResult,
  type CreditApplication,
  type IrisMeasurements,
  type Models,
  type ParityResult,
} from './src/demo';
import { reference } from './src/models/reference';

export default function App() {
  return (
    <SafeAreaProvider>
      <StatusBar barStyle="dark-content" />
      <SafeAreaView style={styles.safe} edges={['top', 'left', 'right']}>
        <Demo />
      </SafeAreaView>
    </SafeAreaProvider>
  );
}

function Demo() {
  const [models, setModels] = useState<Models | null>(null);
  const [loadMs, setLoadMs] = useState(0);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const start = now();
    loadDemoModels()
      .then(m => {
        setLoadMs(now() - start);
        setModels(m);
      })
      .catch(e => setError(String(e?.message ?? e)));
  }, []);

  return (
    <ScrollView contentContainerStyle={styles.content}>
      <Text style={styles.title}>react-native-forest</Text>
      <Text style={styles.subtitle}>
        XGBoost and LightGBM on device, over JSI
      </Text>

      {error ? (
        <Card title="Failed to load models">
          <Text style={styles.error}>{error}</Text>
        </Card>
      ) : !models ? (
        <ActivityIndicator style={styles.loading} />
      ) : (
        <>
          <Text style={styles.meta}>
            runtime {runtimeVersion()} · both models parsed in{' '}
            {loadMs.toFixed(1)} ms
          </Text>
          <CreditRiskCard models={models} />
          <IrisCard models={models} />
          <ParityCard models={models} />
          <BenchmarkCard models={models} />
        </>
      )}
    </ScrollView>
  );
}

// ---------------------------------------------------------------------------
// XGBoost: live credit scoring
// ---------------------------------------------------------------------------

const DEFAULT_APPLICATION: CreditApplication = {
  age: 34,
  income_k: 58,
  debt_to_income: 0.35,
  credit_utilization: 0.45,
  late_payments_12m: 1,
  years_employed: 4,
  open_accounts: 6,
};

function riskBand(p: number) {
  if (p < 0.1) return { label: 'Low risk', color: colors.good };
  if (p < 0.3) return { label: 'Medium risk', color: colors.warn };
  return { label: 'High risk', color: colors.bad };
}

function CreditRiskCard({ models }: { models: Models }) {
  const [app, setApp] = useState<CreditApplication>(DEFAULT_APPLICATION);
  // Scoring is synchronous and takes microseconds, so it runs on every render.
  const { probability, micros } = useMemo(
    () => scoreApplication(models.creditRisk, app),
    [models, app],
  );
  const band = riskBand(probability);
  const set =
    <K extends keyof CreditApplication>(key: K) =>
    (v: CreditApplication[K]) =>
      setApp(a => ({ ...a, [key]: v }));

  return (
    <Card
      title="Credit risk"
      subtitle={`XGBoost · ${models.creditRisk.objective} · ${models.creditRisk.numTrees} trees`}
    >
      <ProbabilityBar
        label={`Probability of default · ${band.label}`}
        value={probability}
        color={band.color}
      />
      <Text style={styles.latency}>
        scored in {micros.toFixed(0)} µs on the JS thread
      </Text>

      <Stepper
        label="Age"
        value={app.age}
        step={1}
        min={21}
        max={75}
        onChange={set('age')}
      />
      <Stepper
        label="Income"
        value={app.income_k}
        step={5}
        min={10}
        max={250}
        unit="k"
        onChange={set('income_k')}
      />
      <Stepper
        label="Debt to income"
        value={app.debt_to_income}
        step={0.05}
        min={0}
        max={1.2}
        decimals={2}
        onChange={set('debt_to_income')}
      />
      <Stepper
        label="Credit utilization"
        value={app.credit_utilization}
        step={0.05}
        min={0}
        max={1}
        decimals={2}
        onChange={set('credit_utilization')}
      />
      <Stepper
        label="Late payments (12m)"
        value={app.late_payments_12m}
        step={1}
        min={0}
        max={10}
        onChange={set('late_payments_12m')}
      />
      <Stepper
        label="Years employed"
        value={app.years_employed}
        step={1}
        min={0}
        max={40}
        onChange={set('years_employed')}
      />
      <Stepper
        label="Open accounts"
        value={app.open_accounts}
        step={1}
        min={0}
        max={15}
        onChange={set('open_accounts')}
      />

      <View style={styles.row}>
        <Chip
          title={
            app.years_employed === null
              ? 'Employment: unknown'
              : 'Mark employment unknown'
          }
          active={app.years_employed === null}
          onPress={() =>
            set('years_employed')(app.years_employed === null ? 4 : null)
          }
        />
        <Chip title="Reset" onPress={() => setApp(DEFAULT_APPLICATION)} />
      </View>
      <Text style={styles.note}>
        Unknown values are passed as null and follow the branch XGBoost learned
        for missing data.
      </Text>
    </Card>
  );
}

// ---------------------------------------------------------------------------
// LightGBM: multiclass
// ---------------------------------------------------------------------------

const IRIS_PRESETS: Record<string, IrisMeasurements> = {
  setosa: {
    sepal_length: 5.0,
    sepal_width: 3.4,
    petal_length: 1.5,
    petal_width: 0.2,
  },
  versicolor: {
    sepal_length: 5.9,
    sepal_width: 2.8,
    petal_length: 4.3,
    petal_width: 1.3,
  },
  virginica: {
    sepal_length: 6.6,
    sepal_width: 3.0,
    petal_length: 5.6,
    petal_width: 2.1,
  },
};
const SPECIES_COLORS = ['#7C3AED', '#0891B2', '#DB2777'];

function IrisCard({ models }: { models: Models }) {
  const [m, setM] = useState<IrisMeasurements>(IRIS_PRESETS.versicolor);
  const { probabilities, micros } = useMemo(
    () => classifyIris(models.iris, m),
    [models, m],
  );
  const best = probabilities.indexOf(Math.max(...probabilities));
  const set = (key: keyof IrisMeasurements) => (v: number) =>
    setM(prev => ({ ...prev, [key]: v }));

  return (
    <Card
      title="Iris species"
      subtitle={`LightGBM · ${models.iris.objective} · ${models.iris.numOutputs} classes · ${models.iris.numTrees} trees`}
    >
      <View style={styles.row}>
        {Object.keys(IRIS_PRESETS).map(name => (
          <Chip
            key={name}
            title={name}
            onPress={() => setM(IRIS_PRESETS[name])}
          />
        ))}
      </View>
      {IRIS_SPECIES.map((s, i) => (
        <ProbabilityBar
          key={s}
          label={i === best ? `${s}  ✓` : s}
          value={probabilities[i]}
          color={SPECIES_COLORS[i]}
        />
      ))}
      <Text style={styles.latency}>classified in {micros.toFixed(0)} µs</Text>
      <Stepper
        label="Sepal length"
        value={m.sepal_length}
        step={0.1}
        min={4}
        max={8}
        decimals={1}
        unit=" cm"
        onChange={set('sepal_length')}
      />
      <Stepper
        label="Sepal width"
        value={m.sepal_width}
        step={0.1}
        min={2}
        max={4.5}
        decimals={1}
        unit=" cm"
        onChange={set('sepal_width')}
      />
      <Stepper
        label="Petal length"
        value={m.petal_length}
        step={0.1}
        min={1}
        max={7}
        decimals={1}
        unit=" cm"
        onChange={set('petal_length')}
      />
      <Stepper
        label="Petal width"
        value={m.petal_width}
        step={0.1}
        min={0.1}
        max={2.5}
        decimals={1}
        unit=" cm"
        onChange={set('petal_width')}
      />
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Parity with the Python libraries
// ---------------------------------------------------------------------------

function ParityCard({ models }: { models: Models }) {
  const [results, setResults] = useState<ParityResult[] | null>(null);
  return (
    <Card
      title="Parity check"
      subtitle={`Re-predicts rows scored by xgboost ${reference.versions.xgboost} and lightgbm ${reference.versions.lightgbm} in Python`}
    >
      {results ? (
        results.map(r => (
          <View key={r.name} style={styles.parityRow}>
            <Text
              style={[
                styles.parityMark,
                { color: r.passed ? colors.good : colors.bad },
              ]}
            >
              {r.passed ? '✓' : '✗'}
            </Text>
            <Text style={styles.parityText}>
              {r.name}: {r.rows} rows, max difference{' '}
              {r.maxAbsDiff.toExponential(1)}
            </Text>
          </View>
        ))
      ) : (
        <Button
          title="Run parity check"
          onPress={() => setResults(checkParity(models))}
        />
      )}
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Benchmark
// ---------------------------------------------------------------------------

function BenchmarkCard({ models }: { models: Models }) {
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<BenchmarkResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const run = async () => {
    setRunning(true);
    setError(null);
    try {
      setResult(await runBenchmark(models.creditRisk));
    } catch (e: any) {
      setError(String(e?.message ?? e));
    } finally {
      setRunning(false);
    }
  };

  return (
    <Card
      title="Benchmark"
      subtitle="Credit model: 100,000 rows with predictAsync (off the JS thread), then single rows"
    >
      {result ? (
        <View style={[styles.row, styles.stats]}>
          <Stat label="batch total" value={`${result.batchMs.toFixed(0)} ms`} />
          <Stat
            label="per row (batch)"
            value={`${result.microsPerRow.toFixed(2)} µs`}
          />
          <Stat
            label="single row"
            value={`${result.singleRowMicros.toFixed(1)} µs`}
          />
        </View>
      ) : null}
      {error ? <Text style={styles.error}>{error}</Text> : null}
      <Button
        title={running ? 'Running…' : result ? 'Run again' : 'Run benchmark'}
        onPress={run}
        disabled={running}
      />
      {running ? (
        <Text style={styles.note}>
          The UI stays responsive while the batch runs.
        </Text>
      ) : null}
    </Card>
  );
}

const styles = StyleSheet.create({
  safe: { flex: 1, backgroundColor: colors.background },
  content: { padding: 16, paddingBottom: 48 },
  title: { fontSize: 28, fontWeight: '800', color: colors.text },
  subtitle: { fontSize: 15, color: colors.muted, marginBottom: 6 },
  meta: { fontSize: 12, color: colors.muted, marginBottom: 14 },
  loading: { marginTop: 40 },
  error: { color: colors.bad },
  latency: {
    fontSize: 12,
    color: colors.muted,
    marginTop: 2,
    marginBottom: 10,
  },
  note: { fontSize: 12, color: colors.muted, marginTop: 8 },
  row: { flexDirection: 'row', flexWrap: 'wrap', marginTop: 8 },
  stats: { marginBottom: 14 },
  parityRow: { flexDirection: 'row', alignItems: 'center', marginVertical: 4 },
  parityMark: { fontSize: 18, fontWeight: '700', width: 26 },
  parityText: { flex: 1, color: colors.text },
});

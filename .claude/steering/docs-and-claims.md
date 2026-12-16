# Docs, claims and measured numbers

Read this before changing `README.md` or anything in `docs/`, or before writing a claim about
behavior, speed, size, accuracy or another runtime. Most recent PRs were docs fixes (#6 corrected
about 15 inaccurate claims; #7, #10 and #11 shaped the ONNX Runtime comparison). How the site is
*built* is in [example-and-docs.md](example-and-docs.md).

## Verify every claim by running something

- Before writing or changing a statement about behavior, check it by running code: a test, the
  bench, a Python snippet against the real library, or the Hermes host. Reading the source is not
  enough. Examples of claims #6 found wrong: node memory (0.25 MB, not 0.5 MB), the error text
  (`expects 7`, no word `features`), and the RN version floor (0.87 is the peer floor; pure C++
  autolinking arrived in 0.76).
- Quote error messages exactly as the C++ produces them, with the `[react-native-forest] ` prefix.
- If you can't verify a claim, leave it out and tell the user, instead of hedging it into the docs.
- Put how a claim was checked in the commit message: library versions, machine, commands. Commit
  4c5d9c1 is the model.

## Where each number comes from

Several numbers are repeated by hand across files, and some cannot be reproduced from the repo.

| Numbers | Appears in | Source | Reproducible from the repo? |
|---|---|---|---|
| Forest batch / single row, 500 trees, 30 features, 10,000 rows: XGBoost depth 6 **2.25 µs/row, 3.8 µs**; LightGBM 63 leaves **20.4 µs/row, 10.7 µs**; LightGBM float32 about 10% slower | README "Performance", `docs/performance.md` "Benchmarks" | `npm run bench -- <model> 10000`, Apple M4. `bench` prints float64 batch, float32 batch and single row | Partly: the bench is in the repo, but the 500-tree models and the script that trained them are not |
| Ratios **1.2×** (XGBoost) and **1.6×** (LightGBM); "more than 10×" vs Python one row at a time | README intro, `docs/introduction.md`, `docs/performance.md` | Derived from the rows above and the Python row below | Recompute when either side changes |
| Python reference timings: `inplace_predict` 2.75 µs/row, LightGBM `predict` 32–36 µs/row; one row 45 µs / ~120 µs (XGBoost), 26 µs (LightGBM) | README, `docs/performance.md` | Python 3.12, XGBoost 3.4, LightGBM 4.7, same M4 | No script |
| `docs/async-and-threads.md` cost table (4–11 µs per row, 2–20 ms per 1,000 rows, 0.2–2 s per 100,000 rows) | that page | Same models as the bench | Derived from the bench |
| Example parity (1.7e-7, 0), 20,000-row batch 0.9 µs/row, one row through JSI about 2 µs (150-tree model) | `docs/example-app.md` "Results", `docs/performance.md` | `npm run test:jsi` (`example_test.js` running `example/src/demo.ts`), Apple M4 | Yes |
| ONNX Runtime accuracy: 21 of 27 XGBoost, 0 of 24 LightGBM (23 within 1e-6), the per-fixture failure table | README "Compared with ONNX Runtime", `docs/compared-with-onnx.md` | `python scripts/compare_onnx.py` with the versions listed on the page | Yes, but the counts follow the fixture set |
| Forest accuracy: 27 of 27, 24 of 24 | `docs/compared-with-onnx.md` | `npm run test:cpp` | Yes |
| ONNX comparison speed: forest **2.15 / 3.5 µs** (XGBoost), **10.4 / 9.2 µs** (LightGBM); ONNX Runtime 7.2 / 13.5 and 7.1 / 12.7 µs; "about 1.45×" | README, `docs/compared-with-onnx.md` "Speed" | A separate C++ harness timing both engines, float32 input, best of 5 | No: the harness is not in the repo |
| Size: about 0.2 MB (205 KB, iOS arm64 `-O3`), ONNX Runtime 25.8 MB (`libonnxruntime.so`, Android arm64) | README, `docs/compared-with-onnx.md` "Size" | Measured by hand | No |
| About 2,800 lines of C++ | README, `docs/introduction.md` | `cat cpp/*.cpp cpp/*.h \| wc -l` | Yes |
| 51 fixtures ("~50" in prose) | README, `docs/contributing.md`, `testing-and-ci.md` | `ls test/fixtures/*.expected.json` | Yes |
| Version `0.1.0`, "first release in December 2026, one maintainer" | README ONNX table, `docs/compared-with-onnx.md`, `docs/api-reference.md`, `docs/installation.md` | `package.json` | Update on release |

The forest numbers in the ONNX section (2.15, 10.4) come from a different run than the
Performance section (2.25, 20.4). **Don't copy one set over the other to make them agree.** If
they have to agree, re-measure both with the same models and the same harness.

## When a number changes

- **Re-measure; never edit a number by hand.** A new value needs the run that produced it. Record
  the machine, library versions and date (the ONNX page says "Measured in December 2026").
- **Update every copy** listed in the table above, including derived values: ratios, "21 of 27",
  and the fixture counts in prose.
- **A traversal or layout change** in `cpp/ForestModel.cpp` can move every speed number. Re-run
  `npm run bench`. If the 500-tree models aren't available, tell the user which numbers are now stale
  instead of leaving them silently wrong.
- **New fixtures** change the 27 / 24 counts. Re-run `scripts/compare_onnx.py`, or flag that the
  ONNX accuracy section needs a re-run.
- **A release** changes every `0.1.0` and the "first release" wording.

## Comparisons with other runtimes

- **Neutral.** State where the other runtime wins (LightGBM batches, model coverage, maturity,
  hardware acceleration) as plainly as where this library wins. Keep both sides of "Choosing", and
  keep the "Limits of this comparison" section.
- **Say which runtime each result is about**: "In ONNX Runtime, 21 of the 27 XGBoost fixtures
  match", not "21 of 27 pass". Give results for this library their source too (`npm run test:cpp`).
- **Name the version** of every tool involved (onnxmltools, onnx, ONNX Runtime, XGBoost, LightGBM).
- **Disclose the bias**: the fixtures were written for this library, and the tolerances are its own.
- Claim "exact" or "bit-identical" only where a test checks it at that tolerance.

## Style

- Plain declarative sentences, second person, no marketing words ("blazing", "seamless").
- Use "about" for approximate values, µs and MB for units, and always name the machine.
- Sentence-case headings. Internal links use the site's hash form, `#page` or `#page--heading`;
  `npm run docs:build` fails on broken ones.
- When behavior changes, update the matching page and the README table in the same PR.

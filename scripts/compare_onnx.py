"""Convert every fixture to ONNX (onnxmltools) and compare ONNX Runtime's output with
the Python reference predictions in test/fixtures/*.expected.json.

    pip install xgboost lightgbm numpy onnx onnxmltools onnxruntime
    python scripts/compare_onnx.py [--json out.json]

Each fixture is tried with float32 input, then float64 input where the converter allows
it. A case passes when it is within the same tolerance react-native-forest is held to
in test/cpp (XGBoost rtol 2e-5 / atol 2e-6, LightGBM rtol 1e-9 / atol 1e-12).
"""

import argparse
import glob
import json
import os
import warnings

import lightgbm as lgb
import numpy as np
import onnxruntime as ort
import xgboost as xgb
from onnxmltools import convert_lightgbm, convert_xgboost
from onnxmltools.convert.common.data_types import DoubleTensorType, FloatTensorType

warnings.filterwarnings("ignore")
FIXTURES = os.path.join(os.path.dirname(__file__), "..", "test", "fixtures")
TOL = {"xgboost": (2e-5, 2e-6), "lightgbm": (1e-9, 1e-12)}


def xgb_wrapper(path):
    objective = json.loads(xgb.Booster(model_file=path).save_config())["learner"]["objective"]["name"]
    if objective.startswith(("binary:", "multi:")):
        cls = xgb.XGBClassifier
    elif objective.startswith("rank:"):
        cls = xgb.XGBRanker
    else:
        cls = xgb.XGBRegressor
    model = cls()
    model.load_model(path)
    return model


def routes(case, path):
    """Model objects to hand to the converter. XGBoost is tried as a raw Booster and as the
    matching scikit-learn wrapper, since onnxmltools handles some objectives only via one."""
    if case["format"] == "xgboost":
        return [("Booster", lambda: xgb.Booster(model_file=path)), ("sklearn", lambda: xgb_wrapper(path))]
    return [("Booster", lambda: lgb.Booster(model_file=path))]


def convert(case, model, dtype):
    n_feat = len(case["input"][0])
    tensor = FloatTensorType if dtype == np.float32 else DoubleTensorType
    types = [("input", tensor([None, n_feat]))]
    if case["format"] == "xgboost":
        return convert_xgboost(model, initial_types=types)
    return convert_lightgbm(model, initial_types=types, zipmap=False)


def run(case, onx, dtype):
    sess = ort.InferenceSession(onx.SerializeToString(), providers=["CPUExecutionProvider"])
    x = np.array([[np.nan if v is None else v for v in row] for row in case["input"]], dtype=dtype)
    return [np.asarray(o, dtype=np.float64) for o in sess.run(None, {sess.get_inputs()[0].name: x})]


def pick(outputs, expected):
    """ONNX classifiers return (label, probabilities); find the output matching the reference shape."""
    want = expected.shape[1]
    best = None
    for o in outputs:
        o = o.reshape(len(o), -1)
        if o.shape[1] == want:
            cand = o
        elif want == 1 and o.shape[1] == 2:
            cand = o[:, 1:]
        else:
            continue
        err = np.max(np.abs(cand - expected))
        if best is None or err < best[0]:
            best = (err, cand)
    return None if best is None else best[1]


def compare(case, got):
    exp = np.array(case["predict"], dtype=np.float64)
    if got is None:
        return {"status": "error", "detail": "no output with the reference shape"}
    rtol, atol = TOL[case["format"]]
    diff = np.abs(got - exp)
    rel = diff / np.maximum(np.abs(exp), 1e-12)
    bad_rows = int(np.sum(np.any(diff > atol + rtol * np.abs(exp), axis=1)))
    return {
        "status": "pass" if bad_rows == 0 else "mismatch",
        "max_abs": float(diff.max()),
        "max_rel": float(rel.max()),
        "rows_outside_tol": bad_rows,
        "rows": len(exp),
        "rows_off_1e-3": int(np.sum(np.any(diff > 1e-3 + 1e-3 * np.abs(exp), axis=1))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    results = {}
    for exp_path in sorted(glob.glob(os.path.join(FIXTURES, "*.expected.json"))):
        case = json.load(open(exp_path))
        name = case["name"]
        if "iterations" in case:
            results[name] = {"status": "unsupported", "detail": "no iteration-range option at inference"}
            print(f"{name:26s} unsupported: no iteration range")
            continue
        path = os.path.join(FIXTURES, case["model"])
        attempts = {}
        for route, make in routes(case, path):
            for dname, dtype in (("float32", np.float32), ("float64", np.float64)):
                label = f"{route}/{dname}"
                try:
                    onx = convert(case, make(), dtype)
                except Exception as e:  # noqa: BLE001
                    attempts[label] = {"status": "convert_error", "detail": f"{type(e).__name__}: {str(e)[:200]}"}
                    continue
                try:
                    got = pick(run(case, onx, dtype), np.array(case["predict"], dtype=np.float64))
                    attempts[label] = compare(case, got)
                except Exception as e:  # noqa: BLE001
                    attempts[label] = {"status": "runtime_error", "detail": f"{type(e).__name__}: {str(e)[:200]}"}
        scored = [(k, v) for k, v in attempts.items() if "max_abs" in v]
        best = min(scored, key=lambda kv: kv[1]["max_abs"]) if scored else None
        results[name] = {"best": best[0] if best else None, "attempts": attempts}
        if best:
            k, v = best
            verdict = "within 1e-3" if v["rows_off_1e-3"] == 0 else "WRONG"
            print(f"{name:26s} {v['status']:9s} {verdict:11s} max_abs={v['max_abs']:.2e} "
                  f"rows_outside_tol={v['rows_outside_tol']}/{v['rows']} best={k}")
        else:
            errs = sorted({v.get("detail", "")[:100] for v in attempts.values()})
            print(f"{name:26s} FAILED      {' | '.join(errs)}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Step 1 of the dashboard build: read Hameeda's saved deep-learning models and
results and write them as plain JSON for the browser.

    python tools/dashboard/export_models.py --modelling . --part1 ../TAT_MS_INTERCITY \
        --out build/dl_models.json

What it reads (nothing is typed by hand):
  models/<SCOPE>/DL/Full_Model/Selected_Final/
      Full_DNN_seed_*.pt         network weights (read WITHOUT PyTorch, see read_pt)
      x_scaler.joblib            input StandardScaler   (needs scikit-learn + joblib)
      y_scaler.joblib            output StandardScaler
      feature_schema.json, target_schema.json, training_manifest.json
  Results/<SCOPE>/DL/Full_Model/Full_DL_Target_Wise_OOS_Metrics.xlsx
      the saved out-of-sample accuracy for "EV Total TAT (min)"
  Part 1 Training_Data/*.xlsx   SHA-256, to tell whether each model is STALE

If a scope is missing or unreadable it is skipped and reported; the
dashboard then simply shows no deep-learning comparison for that scope.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np

SCOPES = ["COMBINED", "NONSTRICT", "STRICT"]
DTYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
          "LongStorage": np.int64, "IntStorage": np.int32, "BFloat16Storage": None}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


# ------------------------------------------------------------- .pt reader
class _Storage:
    def __init__(self, dtype, key):
        self.dtype, self.key = dtype, key


def _rebuild_tensor(storage, offset, size, stride, *_, **__):
    return ("__tensor__", storage, offset, tuple(size), tuple(stride))


def read_pt(path: Path) -> dict:
    """Load a torch.save()'d dict of tensors without importing torch.
    Works for the zip format torch has used since 1.6."""
    zf = zipfile.ZipFile(path)
    pkl = next(n for n in zf.namelist() if n.endswith("data.pkl"))
    prefix = pkl[: -len("data.pkl")]

    class U(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                return _rebuild_tensor
            if module == "torch" and name.endswith("Storage"):
                return name
            if module == "collections" and name == "OrderedDict":
                import collections
                return collections.OrderedDict
            if module == "torch._utils" and name == "_rebuild_parameter":
                return lambda data, requires_grad, hooks: data
            raise pickle.UnpicklingError(f"refusing to load {module}.{name}")

        def persistent_load(self, pid):
            # ('storage', storage_type, key, location, numel)
            st = pid[1]
            st = st if isinstance(st, str) else getattr(st, "__name__", str(st))
            return _Storage(DTYPES.get(st, np.float32), pid[2])

    obj = U(__import__("io").BytesIO(zf.read(pkl))).load()

    def materialise(x):
        if isinstance(x, tuple) and x and x[0] == "__tensor__":
            _, st, off, size, stride = x
            buf = np.frombuffer(zf.read(prefix + "data/" + st.key), dtype=st.dtype)
            itemsize = buf.dtype.itemsize
            arr = np.lib.stride_tricks.as_strided(buf[off:], shape=size,
                                                  strides=tuple(s * itemsize for s in stride))
            return np.array(arr, dtype=np.float64)
        if isinstance(x, dict):
            return {k: materialise(v) for k, v in x.items()}
        if isinstance(x, list):
            return [materialise(v) for v in x]
        return x

    return materialise(obj)


def find_state_dict(obj: dict) -> dict:
    """The checkpoint is a dict with metadata; the weights sit in a nested dict
    whose keys look like 'network.0.weight'."""
    if any(isinstance(k, str) and k.endswith(".weight") for k in obj):
        return obj
    for v in obj.values():
        if isinstance(v, dict):
            sd = find_state_dict(v)
            if sd:
                return sd
    return {}


def scaler(path: Path) -> dict:
    import joblib  # scikit-learn object; needs scikit-learn installed
    s = joblib.load(path)
    return {"mean": [float(v) for v in s.mean_], "scale": [float(v) for v in s.scale_]}


def saved_accuracy(xlsx: Path) -> dict | None:
    if not xlsx.exists():
        return None
    import pandas as pd
    for sheet in pd.ExcelFile(xlsx).sheet_names:
        t = pd.read_excel(xlsx, sheet_name=sheet)
        tcol = next((c for c in t.columns if str(c).strip().lower() in ("target", "target name")), None)
        if tcol is None:
            continue
        row = t[t[tcol].astype(str).str.strip() == "EV Total TAT (min)"]
        if row.empty:
            continue
        r = row.iloc[0]
        get = lambda *names: next((float(r[c]) for c in t.columns
                                   if str(c).strip().lower() in names and r[c] == r[c]), None)
        return {"mae": get("mae"), "medAE": get("medae", "median ae", "median_ae", "median absolute error"),
                "rmse": get("rmse"), "r2": get("r2", "r²", "r^2"), "source": xlsx.name,
                "cv": "leave-one-pair-out, as saved by full_dl.py"}
    return None


def charging_spec(modelling: Path) -> dict:
    """Vehicle and charger constants, read from src/prediction/charging_time.py."""
    import re
    f = modelling / "src" / "prediction" / "charging_time.py"
    if not f.exists():
        return {}
    txt = f.read_text(encoding="utf-8", errors="ignore")
    grab = lambda pat: (lambda m: float(m.group(1)) if m else None)(re.search(pat, txt))
    out = {
        "batteryKWh": grab(r'"battery_capacity_kwh":\s*([\d.]+)'),
        "kWhPerKm": grab(r'"energy_consumption_kwh_per_km":\s*([\d.]+)'),
        "chargingEff": grab(r'"charging_efficiency":\s*([\d.]+)'),
        "chargerKW": grab(r'"charger_power_kw":\s*([\d.]+)'),
        "socStart": grab(r'^ASSUMED_DEPARTURE_SOC\s*=\s*([\d.]+)'.replace("^", "(?m)^")),
        "socMin": grab(r'(?m)^MINIMUM_SOC\s*=\s*([\d.]+)'),
        "socTarget": grab(r'(?m)^CHARGE_TARGET_SOC\s*=\s*([\d.]+)'),
        "source": "src/prediction/charging_time.py",
    }
    return {k: v for k, v in out.items() if v is not None}


def export_scope(modelling: Path, scope: str, current_hash: dict) -> dict:
    d = modelling / "models" / scope / "DL" / "Full_Model" / "Selected_Final"
    feats = json.loads((d / "feature_schema.json").read_text())["input_features"]
    tj = json.loads((d / "target_schema.json").read_text())
    targets = tj.get("target_columns") or tj.get("targets") or tj.get("output_targets") or next(
        v for v in tj.values() if isinstance(v, list))
    manifest = json.loads((d / "training_manifest.json").read_text())
    seeds = []
    for pt in sorted(d.glob("Full_DNN_seed_*.pt")):
        sd = find_state_dict(read_pt(pt))
        seeds.append({k: v.tolist() for k, v in sd.items()})
    if not seeds:
        raise FileNotFoundError("no Full_DNN_seed_*.pt files")
    trained = manifest.get("input_sha256", {})
    stale = any(current_hash.get(k) != v for k, v in trained.items()) if trained else None
    return {
        "inputs": feats, "targets": targets, "seeds": seeds,
        "x": scaler(d / "x_scaler.joblib"), "y": scaler(d / "y_scaler.joblib"),
        "rows": manifest.get("rows"), "script_version": manifest.get("script_version"),
        "trained_on_sha256": trained,
        "status": "UNKNOWN" if stale is None else ("STALE" if stale else "CURRENT"),
        "accuracy": saved_accuracy(modelling / "Results" / scope / "DL" / "Full_Model"
                                   / "Full_DL_Target_Wise_OOS_Metrics.xlsx"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelling", type=Path, required=True)
    ap.add_argument("--part1", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("build/dl_models.json"))
    a = ap.parse_args()
    tdir = a.part1 / "Data" / "Results" / "Master_Summary" / "Training_Data"
    current = {p.name: sha256(p) for p in tdir.glob("EV_ICE_Training_*.xlsx")}
    out, problems = {"scopes": {}, "training_sha256": current, "charging": charging_spec(a.modelling)}, []
    for sc in SCOPES:
        try:
            out["scopes"][sc] = export_scope(a.modelling, sc, current)
        except Exception as e:  # keep going: the dashboard works without DL
            problems.append(f"{sc}: {e}")
    out["problems"] = problems
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out), encoding="utf-8")
    print(f"wrote {a.out}: scopes {list(out['scopes'])}"
          + (f"; skipped {problems}" if problems else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())

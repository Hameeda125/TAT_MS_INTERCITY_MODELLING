#!/usr/bin/env python3
"""
TAT dashboard data exporter
===========================

Turns whatever is currently in the two repositories into ONE file,
``dashboard_data.json``, that every dashboard reads. That file is the
contract between Hameeda's pipeline and any dashboard:

    TAT_MS_INTERCITY (Part 1)            TAT_MS_INTERCITY_MODELLING (Part 2)
    Data/Results/Master_Summary/         models/**/training_manifest.json
      Training_Data/EV_ICE_Training_*      Results/**/Full_DL_LOPO_OOS_Predictions
                     \\                     /   Results/**/Full_ML_*_TAT*.xlsx
                      \\                   /    src/prediction/charging_time.py
                       export_dashboard_data.py
                                 |
                       exports/dashboard_data.json  ->  dashboard (GitHub Pages / Claude artifact)

What it computes on every run (nothing is hand-typed into the dashboard):
  * data version: SHA-256 of the training workbooks, git commits, row counts
  * freshness: are the saved models trained on the CURRENT training data?
  * route parameters: EV/ICE phase times, min/km, moving-time ratio, dwell,
    charging — recomputed from the current pairs
  * charging assumptions: read from charging_time.py (single source of truth)
  * benchmark: a transparent hybrid estimator scored with leakage-safe
    leave-one-EV-trip-out CV, next to ICE-identity and training-mean baselines
  * saved model performance (DL/ML) re-scored against the same baselines
  * quality checks (physics, pairing rules, leakage, reproducibility)

Usage (from the MODELLING repo root, with Part 1 checked out next to it):
    python tools/dashboard/export_dashboard_data.py \\
        --part1 ../TAT_MS_INTERCITY --modelling . --out exports/dashboard_data.json

Exit codes: 0 ok; 1 hard failure (no training data / contract broken);
2 when --fail-on-stale is given and the models are stale.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA_VERSION = "1.0.0"
EXPORTER_VERSION = "2026-11-02"

PHASES = ["CHARGING_REFUELING", "STOP", "IDLE", "INCHING", "ACC", "DEC", "CRUISE"]
DWELL = ["STOP", "IDLE"]
MOVING = ["INCHING", "ACC", "DEC", "CRUISE"]
SCOPES = ["STRICT", "NONSTRICT", "COMBINED"]

# Route-name normalisation: the pipeline writes the same direction several
# ways ("Madhuravoyal to Madiwala", "Maduravoyal → Madiwala").
PLACE_CANON = {
    "madhuravoyal": "Maduravoyal", "maduravoyal": "Maduravoyal",
    "silk board": "Silk Board", "silkboard": "Silk Board",
    "madiwala": "Madiwala", "chennai": "Chennai",
    "pondicherry": "Pondicherry", "pondi": "Pondicherry",
}


# ---------------------------------------------------------------- helpers
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info(repo: Path) -> dict:
    def run(*args):
        try:
            return subprocess.check_output(
                ["git", "-C", str(repo), *args], text=True,
                stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    return {
        "commit": run("rev-parse", "HEAD"),
        "commit_date": run("log", "-1", "--format=%cI"),
        "subject": run("log", "-1", "--format=%s"),
    }


def clean(obj):
    """Make numpy/pandas values JSON-safe; NaN/inf -> None."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if math.isnan(v) or math.isinf(v) else round(v, 4)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    return obj


def canon_route(text: str) -> str:
    s = str(text).strip()
    parts = re.split(r"\s*(?:→|->|\bto\b)\s*", s, flags=re.I)
    if len(parts) != 2:
        return s
    out = []
    for p in parts:
        key = p.strip().lower()
        out.append(PLACE_CANON.get(key, p.strip().title()))
    return f"{out[0]} → {out[1]}"


def corridor_of(route: str) -> str:
    a, _, b = route.partition(" → ")
    return " ↔ ".join(sorted([a, b]))


def rmse(e) -> float | None:
    e = np.asarray(e, dtype=float)
    e = e[~np.isnan(e)]
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else None


def mae(e) -> float | None:
    e = np.asarray(e, dtype=float)
    e = e[~np.isnan(e)]
    return float(np.mean(np.abs(e))) if len(e) else None


# ---------------------------------------------------------------- loading
def load_training(path: Path, pair_class: str) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name="01_Training_Data", header=None)
    hits = raw.index[raw.iloc[:, 1].astype(str).str.strip().eq("Pair ID")]
    if not len(hits):
        raise ValueError(f"{path.name}: header row with 'Pair ID' not found")
    hdr = hits[0]
    df = raw.iloc[hdr + 1:].copy()
    df.columns = [str(c).strip() for c in raw.iloc[hdr].values]
    df = df.dropna(subset=["Pair ID"]).reset_index(drop=True)
    for c in df.columns:
        if "(" in c:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Pair Class"] = df.get("Pair Class", pair_class)
    df["route"] = df["Route Direction"].map(canon_route)
    df["corridor"] = df["route"].map(corridor_of)
    df["ev_trip"] = df["EV Date"].astype(str) + "|" + df["route"]
    df["ice_trip"] = (df["ICE Date"].astype(str) + " "
                      + df["ICE Start Time"].astype(str) + "|" + df["route"])
    # Stable key: survives Pair ID renumbering between pipeline runs.
    df["pair_key"] = [
        hashlib.sha1("|".join(map(str, [r.route, r["EV Date"], r["EV Start Time"],
                                         r["ICE Date"], r["ICE Start Time"]])).encode()
                     ).hexdigest()[:12]
        for _, r in df.iterrows()]
    for v in ("EV", "ICE"):
        df[f"{v}_dwell"] = sum(df[f"{v} {p} Time (min)"] for p in DWELL)
        df[f"{v}_moving"] = sum(df[f"{v} {p} Time (min)"] for p in MOVING)
        df[f"{v}_charging"] = df[f"{v} CHARGING_REFUELING Time (min)"]
    return df


def read_charging_spec(charging_py: Path) -> dict:
    """Read the vehicle/charger constants straight out of charging_time.py."""
    spec = {"source": str(charging_py.name), "found": False}
    if not charging_py.exists():
        return spec
    tree = ast.parse(charging_py.read_text(encoding="utf-8", errors="ignore"))
    consts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            try:
                consts[name] = ast.literal_eval(node.value)
            except Exception:
                pass
    m = re.search(r'"battery_capacity_kwh":\s*([\d.]+).*?"energy_consumption_kwh_per_km":\s*([\d.]+)'
                  r'.*?"charging_efficiency":\s*([\d.]+).*?"charger_power_kw":\s*([\d.]+)',
                  charging_py.read_text(encoding="utf-8", errors="ignore"), re.S)
    if m:
        spec.update(found=True,
                    battery_capacity_kwh=float(m.group(1)),
                    energy_consumption_kwh_per_km=float(m.group(2)),
                    charging_efficiency=float(m.group(3)),
                    charger_power_kw=float(m.group(4)))
    spec["departure_soc"] = consts.get("ASSUMED_DEPARTURE_SOC")
    spec["minimum_soc"] = consts.get("MINIMUM_SOC")
    spec["charge_target_soc"] = consts.get("CHARGE_TARGET_SOC")
    spec["script_version"] = consts.get("SCRIPT_VERSION")
    spec["vehicle_id"] = consts.get("DEFAULT_VEHICLE_ID")
    return spec


def charging_minutes(distance_km, spec, plug_overhead_min=0.0):
    """Same energy logic as charging_time.py, constant-power approximation."""
    C = spec["battery_capacity_kwh"]
    need = distance_km * spec["energy_consumption_kwh_per_km"]
    usable = C * (spec["departure_soc"] - spec["minimum_soc"])
    if need <= usable:
        return 0.0, 0
    deficit = need - usable
    per_stop = C * (spec["charge_target_soc"] - spec["minimum_soc"])
    stops = math.ceil(deficit / per_stop)
    minutes = deficit / spec["charging_efficiency"] / spec["charger_power_kw"] * 60.0
    return minutes + stops * plug_overhead_min, stops


# ---------------------------------------------------------------- analysis
def route_parameters(df: pd.DataFrame) -> list[dict]:
    out = []
    for route, g in df.groupby("route"):
        rec = {
            "route": route, "corridor": corridor_of(route),
            "n_pairs": len(g), "n_strict": int((g["Pair Class"] == "STRICT").sum()),
            "n_unique_ev_trips": g["ev_trip"].nunique(),
            "n_unique_ice_trips": g["ice_trip"].nunique(),
            "ev_distance_km_mean": g["EV Total Distance (km)"].mean(),
            "ev_distance_km_min": g["EV Total Distance (km)"].min(),
            "ev_distance_km_max": g["EV Total Distance (km)"].max(),
            "ev_tat_min_mean": g["EV Total TAT (min)"].mean(),
            "ice_tat_min_mean": g["ICE Total TAT (min)"].mean(),
            "ev_min_per_km": (g["EV Total TAT (min)"] / g["EV Total Distance (km)"]).mean(),
            "ice_min_per_km": (g["ICE Total TAT (min)"] / g["ICE Total Distance (km)"]).mean(),
            # ratio of sums: robust for small n
            "moving_time_ratio_ev_over_ice": g["EV_moving"].sum() / g["ICE_moving"].sum(),
            "ev_dwell_min_mean": g["EV_dwell"].mean(),
            "ice_dwell_min_mean": g["ICE_dwell"].mean(),
            "ev_charging_min_mean": g["EV_charging"].mean(),
            "ev_charging_min_max": g["EV_charging"].max(),
            "share_pairs_with_charging": float((g["EV_charging"] > 0).mean()),
            "phase_time_min": {
                v: {p: g[f"{v} {p} Time (min)"].mean() for p in PHASES} for v in ("EV", "ICE")
            },
        }
        out.append(rec)
    return out


def hybrid_predict(train: pd.DataFrame, test: pd.DataFrame, spec: dict, dwell_mode: str):
    """
    Transparent hybrid estimator (the algorithm the dashboard exposes):
        EV TAT = ICE moving time × route moving-time ratio
               + dwell (ICE observed dwell, or route EV mean dwell)
               + charging (physics from charging_time.py constants)
    All route quantities are learned from `train` only.
    """
    preds = []
    all_ratio = train["EV_moving"].sum() / train["ICE_moving"].sum()
    for _, r in test.iterrows():
        g = train[train["route"] == r["route"]]
        ratio = g["EV_moving"].sum() / g["ICE_moving"].sum() if len(g) else all_ratio
        if dwell_mode == "ice":
            dwell = r["ICE_dwell"]
        else:
            dwell = g["EV_dwell"].mean() if len(g) else train["EV_dwell"].mean()
        chg = charging_minutes(r["ICE Total Distance (km)"], spec)[0] if spec.get("found") else 0.0
        preds.append(r["ICE_moving"] * ratio + dwell + chg)
    return np.array(preds)


def leakage_safe_benchmark(df: pd.DataFrame, spec: dict) -> dict:
    """Leave-one-EV-trip-out: every pair that re-uses the held-out EV trip is
    held out together, so no EV recording is in train and test at once."""
    y = df["EV Total TAT (min)"].to_numpy()
    p_ice = np.full(len(df), np.nan)
    p_ev = np.full(len(df), np.nan)
    p_mean = np.full(len(df), np.nan)
    for trip in df["ev_trip"].unique():
        te = (df["ev_trip"] == trip).to_numpy()
        tr = df[~te]
        if tr.empty:
            continue
        p_ice[te] = hybrid_predict(tr, df[te], spec, "ice")
        p_ev[te] = hybrid_predict(tr, df[te], spec, "route_mean")
        p_mean[te] = tr["EV Total TAT (min)"].mean()
    ident = df["ICE Total TAT (min)"].to_numpy()
    df["pred_hybrid_ice_dwell"] = p_ice
    df["pred_hybrid_route_dwell"] = p_ev
    df["pred_identity"] = ident
    rows = []
    for scope in SCOPES:
        m = (df["Pair Class"] == scope).to_numpy() if scope != "COMBINED" else np.ones(len(df), bool)
        for name, p in [("ICE identity (EV TAT = ICE TAT)", ident),
                        ("Training mean", p_mean),
                        ("Hybrid: ICE dwell", p_ice),
                        ("Hybrid: route-mean dwell", p_ev)]:
            rows.append({"scope": scope, "model": name, "n": int(m.sum()),
                         "rmse_min": rmse(p[m] - y[m]), "mae_min": mae(p[m] - y[m]),
                         "cv": "leave-one-EV-trip-out (leakage-safe)",
                         "evaluated_on": "current training data"})
    return {"rows": rows}


def js_benchmark(df: pd.DataFrame, hyb: dict, old: dict) -> dict:
    """Replace the Python hybrid rows with the dashboard's own method (computed by
    build_dashboard.js with the same engine the browser runs)."""
    per = hyb.get("per_pair", {})
    df["pred_hybrid_route_dwell"] = df["Pair ID"].map(lambda k: per.get(k, {}).get("hybrid_COMBINED"))
    df["pred_dl_now"] = df["Pair ID"].map(lambda k: per.get(k, {}).get("dl_COMBINED"))
    rows = [r for r in old["rows"] if not r["model"].startswith("Hybrid")]
    for sc, v in hyb.get("scopes", {}).items():
        val = v["validation"]
        rows.append({"scope": sc, "model": "Hybrid benchmark (calibrated ratios)", "n": val["n"],
                     "rmse_min": val["rmse"], "mae_min": val["mae"], "cv": val["cv"], "evaluated_on": "current training data"})
    return {"rows": rows, "primary": hyb.get("primary")}


def unseen_dl(df: pd.DataFrame, modelling: Path) -> dict | None:
    """Compare current targets absent from the saved results. Membership is unverified."""
    p = modelling / "Results" / "COMBINED" / "DL" / "Full_Model" / "Full_DL_LOPO_OOS_Predictions.xlsx"
    if not p.exists() or "pred_dl_now" not in df:
        return None
    seen = set(pd.read_excel(p)["Actual EV Total TAT (min)"].round(3))
    new = df[~df["EV Total TAT (min)"].round(3).isin(seen) & df["pred_dl_now"].notna()]
    if new.empty:
        return {"n": 0}
    y = new["EV Total TAT (min)"]
    out = {"n": int(len(new)), "n_ev_recordings": int(new["ev_trip"].nunique()), "pairs": list(new["Pair ID"])}
    for k, col in [("dl", "pred_dl_now"), ("hybrid", "pred_hybrid_route_dwell"), ("identity", "ICE Total TAT (min)")]:
        e = new[col].astype(float) - y
        out[k] = {"mae": mae(e), "rmse": rmse(e), "medAE": float(np.median(np.abs(e)))}
    return out


def saved_model_performance(df: pd.DataFrame, modelling: Path, current_rows: dict) -> list[dict]:
    """Re-score the saved Full-DL OOS predictions on the rows they cover,
    next to ICE identity on exactly the same rows."""
    out = []
    lookup = df.assign(k=df["EV Total TAT (min)"].round(3)).drop_duplicates("k").set_index("k")
    for scope in SCOPES:
        p = modelling / "Results" / scope / "DL" / "Full_Model" / "Full_DL_LOPO_OOS_Predictions.xlsx"
        if not p.exists():
            continue
        d = pd.read_excel(p)
        d["k"] = d["Actual EV Total TAT (min)"].round(3)
        d = d.join(lookup[["ICE Total TAT (min)"]], on="k")
        ok = d["ICE Total TAT (min)"].notna()
        y = d["Actual EV Total TAT (min)"]
        out.append({
            "scope": scope, "model": "Full DL ensemble (saved OOS, pair-LOPO)",
            "n": int(len(d)), "n_matched_to_current_data": int(ok.sum()),
            "rmse_min": rmse((d["Predicted EV Total TAT (min)"] - y)[ok]),
            "mae_min": mae((d["Predicted EV Total TAT (min)"] - y)[ok]),
            "identity_rmse_same_rows": rmse((d["ICE Total TAT (min)"] - y)[ok]),
            "identity_mae_same_rows": mae((d["ICE Total TAT (min)"] - y)[ok]),
            "rows_in_current_data": current_rows.get(scope),
            "cv": "leave-one-pair-out (as saved)",
        })
        for kind, sheet, mcol in [("Direct", "Direct_TAT_Metrics", "Model"),
                                  ("Reconstructed", "TAT_Metrics", "Model")]:
            f = modelling / "Results" / scope / "ML" / "Full_Model" / (
                "Full_ML_Direct_TAT_Benchmark.xlsx" if kind == "Direct" else "Full_ML_Reconstructed_TAT.xlsx")
            if not f.exists():
                continue
            t = pd.read_excel(f, sheet_name=sheet)
            if "SOC Scenario" in t.columns:
                t = t[t["SOC Scenario"] == "PRIMARY"]
            for _, r in t.iterrows():
                out.append({"scope": scope, "model": f"ML {kind}: {r[mcol]}", "n": int(r["N"]),
                            "rmse_min": r["RMSE"], "mae_min": r["MAE"],
                            "rows_in_current_data": current_rows.get(scope),
                            "cv": "leave-one-pair-out (as saved)"})
    return out


def freshness(modelling: Path, current_hash: dict, current_rows: dict) -> dict:
    items = []
    for mf in sorted(modelling.glob("models/*/DL/**/training_manifest.json")):
        kind = "DL" if "Selected_Final" in str(mf) else "DL-phase"
        if "OLD_HPO" in str(mf):
            continue
        try:
            j = json.loads(mf.read_text())
        except Exception:
            continue
        trained = j.get("input_sha256", {})
        status = "CURRENT" if trained else "UNKNOWN"
        for fname, h in trained.items():
            if current_hash.get(fname) != h:
                status = "STALE"
        items.append({"artifact": str(mf.relative_to(modelling)), "kind": kind,
                      "scope": j.get("dataset_scope"), "trained_rows": j.get("rows"),
                      "script_version": j.get("script_version"), "status": status,
                      "method": "SHA-256 of training workbook"})
    for mf in sorted(modelling.glob("models/*/ML/*/*Manifest*.xlsx")):
        try:
            t = pd.read_excel(mf)
        except Exception:
            continue
        scope = str(t.get("Dataset Scope", t.get("Scope", pd.Series([None]))).iloc[0])
        rows = t["Rows"].iloc[0] if "Rows" in t.columns else None
        cur = current_rows.get(scope)
        status = "UNKNOWN" if rows is None or cur is None else ("CURRENT" if int(rows) == cur else "STALE")
        items.append({"artifact": str(mf.relative_to(modelling)), "kind": "ML", "scope": scope,
                      "trained_rows": rows, "script_version": t.get("Script Version", pd.Series([None])).iloc[0],
                      "status": status, "method": "row count (no hash recorded)"})
    # The dashboard runs the DL model, so its freshness drives the warning; ML is reported only.
    dl_items = [i for i in items if i["kind"] == "DL"]
    stale = sum(i["status"] == "STALE" for i in dl_items)
    return {"items": items, "n_stale": stale, "n_total": len(dl_items),
            "ml_stale": sum(i["status"] == "STALE" for i in items if i["kind"] != "DL"),
            "overall": "STALE" if stale else ("UNKNOWN" if not dl_items or any(i["status"] == "UNKNOWN" for i in dl_items) else "CURRENT")}


def quality_checks(df: pd.DataFrame, part1: Path, modelling: Path, fresh: dict) -> list[dict]:
    checks = []

    def add(cid, severity, title, value, detail):
        checks.append({"id": cid, "severity": severity, "title": title, "value": value, "detail": detail})

    # leakage / independence
    reuse = df.groupby("ev_trip").size()
    shared = int((reuse > 1).sum())
    add("LEAK-01", "high" if shared else "ok", "EV recordings re-used across pairs",
        f"{shared} of {df['ev_trip'].nunique()} EV trips",
        f"{len(df)} pairs but only {df['ev_trip'].nunique()} distinct EV recordings. "
        "Pair-level LOPO leaves copies of the held-out EV trip in training.")
    spread = df.groupby("ev_trip")["EV Total TAT (min)"].agg(lambda s: s.max() - s.min())
    add("TGT-01", "high" if spread.max() > 30 else "ok",
        "Same EV trip gives different target TAT after pair cropping",
        f"max spread {spread.max():.0f} min",
        "The EV target depends on which ICE trip it was paired with (crop window), not only on the EV.")
    # pairing rules
    s = df[df["Pair Class"] == "STRICT"]
    bad_time = int((s["Start-Time Difference (min)"] > 120).sum())
    bad_day = int((s["EV Date"].astype(str) != s["ICE Date"].astype(str)).sum())
    add("PAIR-01", "medium" if bad_time or bad_day else "ok",
        "STRICT pairs breaking the configured rule (same day, start within 120 min)",
        f"{bad_time} over 120 min, {bad_day} on different dates",
        "settings.yaml: strict_pair_same_day / strict_start_time_tolerance_minutes = 120.")
    # physics of phase attribution
    for v in ("EV", "ICE"):
        sp = df[f"{v} INCHING Average Speed (km/h)"]
        add(f"PHY-{v}-INCH", "medium" if (sp > 5).any() else "ok",
            f"{v} INCHING average speed above the 5 km/h inching ceiling",
            f"{int((sp > 5).sum())}/{len(sp)} pairs (max {sp.max():.1f} km/h)",
            "Distance of an interval is credited to the phase of its end point; with 10–20 s gaps this "
            "moves cruising distance into slow phases.")
        sp = df[f"{v} IDLE Average Speed (km/h)"]
        add(f"PHY-{v}-IDLE", "medium" if (sp > 1).any() else "ok",
            f"{v} IDLE average speed above 1 km/h",
            f"{int((sp > 1).sum())}/{len(sp)} pairs (max {sp.max():.1f} km/h)",
            "An idling bus should cover ~0 km; positive IDLE distance indicates interval mis-attribution.")
    # charging events missing from the manual log
    usable_km = None
    long_no_chg = df[(df["EV Total Distance (km)"] > 250) & (df["EV_charging"] <= 0)]
    add("CHG-01", "high" if len(long_no_chg) else "ok",
        "Long EV trips (>250 km) with zero recorded charging",
        f"{long_no_chg['ev_trip'].nunique()} EV trips / {len(long_no_chg)} pairs",
        "Charging comes from the manual trip log; when the log entry is missing the charging dwell is "
        "booked as STOP. Affected: " + ", ".join(sorted(long_no_chg["ev_trip"].unique())))
    # time-of-day mismatch
    def hour(t):
        try:
            return int(str(t).split(":")[0])
        except Exception:
            return np.nan
    night = lambda h: (h >= 21) | (h < 5)
    evn, icen = night(df["EV Start Time"].map(hour)), night(df["ICE Start Time"].map(hour))
    mism = int((evn != icen).sum())
    add("PAIR-02", "medium" if mism else "ok", "Pairs mixing a day trip with a night trip",
        f"{mism}/{len(df)} pairs", "Traffic regime differs; the EV–ICE gap then measures traffic, not powertrain.")
    # reproducibility
    empty_cfg = [p.name for p in (modelling / "config").glob("*.yaml") if p.stat().st_size == 0]
    add("REPRO-01", "medium" if empty_cfg else "ok", "Empty config files in the modelling repo",
        f"{len(empty_cfg)} empty", ", ".join(empty_cfg) or "none")
    hard = 0
    for root in (part1, modelling):
        for py in root.rglob("*.py"):
            if ".git" in py.parts:
                continue
            hard += len(re.findall(r"[A-Z]:\\\\|[A-Z]:\\[A-Za-z]|[A-Z]:/[A-Za-z]",
                                   py.read_text(encoding="utf-8", errors="ignore")))
    add("REPRO-02", "medium" if hard else "ok", "Hard-coded Windows drive paths in code",
        f"{hard} occurrences", "Blocks running the pipeline on GitHub Actions or another machine.")
    reqs = [p for root in (part1, modelling) for p in root.glob("requirements*.txt")]
    add("REPRO-03", "medium" if not reqs else "ok", "Pinned Python dependencies",
        "missing" if not reqs else ", ".join(p.name for p in reqs),
        "Without requirements.txt CI cannot rebuild the same environment.")
    add("FRESH-01", "high" if fresh["overall"] == "STALE" else "ok",
        "Deep-learning models trained on the current training data",
        f"{fresh['n_stale']} of {fresh['n_total']} model sets stale",
        "Compares training_manifest.json SHA-256 (DL) / row counts (ML) with today's training files.")
    names = sorted(set(df["Route Direction"].astype(str)))
    odd = [n for n in names if n != canon_route(n)]
    add("DATA-01", "low" if odd else "ok",
        "Route names not in one canonical spelling",
        f"{len(odd)} of {len(names)} direction labels",
        "Non-canonical: " + "; ".join(odd) + ". Dashboards keyed on 'Maduravoyal → Madiwala' miss these rows."
        if odd else "all canonical")
    return checks


def scan_sampling(part1: Path, df: pd.DataFrame, limit: int | None = None) -> list[dict]:
    """Optional (slow): median GPS sampling interval per vehicle per pair."""
    out = []
    files = sorted((part1 / "Data" / "Results" / "Paired").glob("*/*.xlsx"))
    for f in files[:limit] if limit else files:
        pid = f.name.split("_")[0] + "_" + f.name.split("_")[1]
        rec = {"pair_id": pid}
        for v, sh in (("ev", "01_EV_Cropped_Data"), ("ice", "02_ICE_Cropped_Data")):
            try:
                t = pd.read_excel(f, sheet_name=sh, usecols=["Time Difference (s)"])["Time Difference (s)"][1:]
                rec[f"{v}_median_dt_s"] = float(t.median())
                rec[f"{v}_gaps_over_60s"] = int((t > 60).sum())
            except Exception:
                pass
        out.append(rec)
    return out


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part1", type=Path, required=True)
    ap.add_argument("--modelling", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("exports/dashboard_data.json"))
    ap.add_argument("--scan-sampling", action="store_true", help="read every Paired workbook (slow)")
    ap.add_argument("--fail-on-stale", action="store_true")
    ap.add_argument("--hybrid", type=Path, default=None,
                    help="build/hybrid_validation.json from build_dashboard.js: use the dashboard's own method for the benchmark")
    a = ap.parse_args()

    tdir = a.part1 / "Data" / "Results" / "Master_Summary" / "Training_Data"
    files = {c: tdir / f"EV_ICE_Training_{c}.xlsx" for c in ("STRICT", "NONSTRICT")}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        print("ERROR: training data missing:", missing, file=sys.stderr)
        return 1

    df = pd.concat([load_training(p, c) for c, p in files.items()], ignore_index=True)
    required = ["EV Total TAT (min)", "ICE Total TAT (min)", "EV Total Distance (km)"]
    lost = [c for c in required if c not in df.columns]
    if lost:
        print("ERROR: data contract broken, missing columns:", lost, file=sys.stderr)
        return 1

    hashes = {p.name: sha256(p) for p in files.values()}
    rows = {"STRICT": int((df["Pair Class"] == "STRICT").sum()),
            "NONSTRICT": int((df["Pair Class"] == "NONSTRICT").sum()),
            "COMBINED": len(df)}
    spec = read_charging_spec(a.modelling / "src" / "prediction" / "charging_time.py")
    fresh = freshness(a.modelling, hashes, rows)
    bench = leakage_safe_benchmark(df, spec)
    hyb = json.loads(a.hybrid.read_text()) if a.hybrid and a.hybrid.exists() else None
    if hyb:
        bench = js_benchmark(df, hyb, bench)

    dates = pd.to_datetime(df["EV Date"], dayfirst=True, errors="coerce")
    data = {
        "schema_version": SCHEMA_VERSION,
        "exporter_version": EXPORTER_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "part1": {"repo": "Hameeda125/TAT_MS_INTERCITY", **git_info(a.part1)},
            "modelling": {"repo": "Hameeda125/TAT_MS_INTERCITY_MODELLING", **git_info(a.modelling)},
            "training_files": {n: {"sha256": h, "rows": rows["STRICT" if "_STRICT" in n else "NONSTRICT"]}
                               for n, h in hashes.items()},
            "data_version": hashlib.sha256("".join(sorted(hashes.values())).encode()).hexdigest()[:12],
        },
        "dataset": {
            "rows": rows,
            "unique_ev_trips": int(df["ev_trip"].nunique()),
            "unique_ice_trips": int(df["ice_trip"].nunique()),
            "routes": int(df["route"].nunique()),
            "date_from": dates.min().date().isoformat() if dates.notna().any() else None,
            "date_to": dates.max().date().isoformat() if dates.notna().any() else None,
        },
        "freshness": fresh,
        "charging_spec": spec,
        "route_parameters": route_parameters(df),
        "benchmark": bench,
        "saved_model_performance": saved_model_performance(df, a.modelling, rows),
        "dl_unseen_pairs": unseen_dl(df, a.modelling),
        "quality_checks": quality_checks(df, a.part1, a.modelling, fresh),
        "pairs": [{
            "pair_key": r.pair_key, "pair_id": r["Pair ID"], "pair_class": r["Pair Class"],
            "route": r.route, "corridor": r.corridor,
            "ev_date": str(r["EV Date"]), "ev_start": str(r["EV Start Time"]),
            "ice_date": str(r["ICE Date"]), "ice_start": str(r["ICE Start Time"]),
            "start_diff_min": r["Start-Time Difference (min)"],
            "ev_distance_km": r["EV Total Distance (km)"], "ice_distance_km": r["ICE Total Distance (km)"],
            "ev_tat_min": r["EV Total TAT (min)"], "ice_tat_min": r["ICE Total TAT (min)"],
            "ev_charging_min": r.EV_charging, "ev_dwell_min": r.EV_dwell, "ice_dwell_min": r.ICE_dwell,
            "ev_moving_min": r.EV_moving, "ice_moving_min": r.ICE_moving,
            "pred_hybrid_ice_dwell": r.pred_hybrid_ice_dwell,
            "pred_hybrid_route_dwell": r.pred_hybrid_route_dwell,
            "pred_charging_min": (charging_minutes(r["ICE Total Distance (km)"], spec)[0]
                                  if spec.get("found") else None),
        } for _, r in df.iterrows()],
    }
    if a.scan_sampling:
        data["sampling"] = scan_sampling(a.part1, df)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(clean(data), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {a.out}  | data_version {data['source']['data_version']} | "
          f"{rows['COMBINED']} pairs | models {fresh['overall']}")
    if a.fail_on_stale and fresh["overall"] == "STALE":
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

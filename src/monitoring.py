"""Drift monitoring: PSI for every feature, KS test for numeric features.

Thresholds (see config): PSI < 0.10 stable, 0.10-0.25 warn, > 0.25 alert.
KS p-value < 0.01 on a numeric feature is also flagged.
Retraining trigger (documented policy): any feature in ALERT, or >= 3 in WARN,
or a drop of > 0.05 in PR-AUC once delayed churn labels arrive.

Usage:
    python -m src.monitoring --current data/processed/test.csv
    python -m src.monitoring --current data/processed/test.csv --simulate-drift
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src import config

EPS = 1e-6


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    ref, cur = ref.dropna().to_numpy(), cur.dropna().to_numpy()
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    return float(np.sum((c - r) * np.log((c + EPS) / (r + EPS))))


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    r = ref.fillna("<missing>").value_counts(normalize=True)
    c = cur.fillna("<missing>").value_counts(normalize=True)
    cats = r.index.union(c.index)
    r, c = r.reindex(cats, fill_value=0).to_numpy(), c.reindex(cats, fill_value=0).to_numpy()
    return float(np.sum((c - r) * np.log((c + EPS) / (r + EPS))))


def status(psi: float) -> str:
    if np.isnan(psi):
        return "n/a"
    return "ALERT" if psi > config.PSI_ALERT else "WARN" if psi > config.PSI_WARN else "OK"


def drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    rows = []
    for col in config.NUMERIC_FEATURES:
        ref, cur = pd.to_numeric(reference[col], errors="coerce"), pd.to_numeric(current[col], errors="coerce")
        psi = psi_numeric(ref, cur)
        ks = ks_2samp(ref.dropna(), cur.dropna())
        st = status(psi)
        if ks.pvalue < config.KS_PVALUE_ALERT and st == "OK":
            st = "WARN"
        rows.append({"feature": col, "type": "numeric", "psi": round(psi, 4),
                     "ks_stat": round(float(ks.statistic), 4), "ks_pvalue": float(ks.pvalue), "status": st})
    for col in config.CATEGORICAL_FEATURES:
        psi = psi_categorical(reference[col], current[col])
        rows.append({"feature": col, "type": "categorical", "psi": round(psi, 4),
                     "ks_stat": None, "ks_pvalue": None, "status": status(psi)})

    n_alert = sum(r["status"] == "ALERT" for r in rows)
    n_warn = sum(r["status"] == "WARN" for r in rows)
    missing_rate = float(current[config.FEATURES].isna().mean().mean())
    return {
        "features": rows,
        "n_alert": n_alert,
        "n_warn": n_warn,
        "current_missing_rate": missing_rate,
        "retrain_recommended": n_alert >= 1 or n_warn >= 3,
    }


def simulate_drift(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Shift prices up 20%, push customers to month-to-month, add missing values."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["MonthlyCharges"] = df["MonthlyCharges"] * 1.2
    flip = rng.random(len(df)) < 0.3
    df.loc[flip, "Contract"] = "Month-to-month"
    df.loc[rng.random(len(df)) < 0.05, "tenure"] = np.nan
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", required=True, help="CSV of recent scoring inputs")
    ap.add_argument("--reference", default=str(config.REFERENCE_PATH))
    ap.add_argument("--simulate-drift", action="store_true")
    ap.add_argument("--out", default=str(config.REPORT_DIR / "drift_report.json"))
    args = ap.parse_args()

    reference = pd.read_csv(args.reference)
    current = pd.read_csv(args.current)
    if args.simulate_drift:
        current = simulate_drift(current)
    report = drift_report(reference, current)

    print(f"{'feature':18s} {'PSI':>7s} {'KS p':>9s}  status")
    for r in report["features"]:
        ksp = f"{r['ks_pvalue']:.2e}" if r["ks_pvalue"] is not None else "-"
        print(f"{r['feature']:18s} {r['psi']:7.4f} {ksp:>9s}  {r['status']}")
    print(f"\nALERT={report['n_alert']} WARN={report['n_warn']} "
          f"retrain_recommended={report['retrain_recommended']}")
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()

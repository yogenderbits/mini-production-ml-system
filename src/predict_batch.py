"""Batch scorer: CSV in -> CSV with churn probabilities out.

Usage:
    python -m src.predict_batch --input data/processed/test.csv --output reports/scored.csv
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from src.inference import ChurnModel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--chunk-size", type=int, default=5000)
    args = ap.parse_args()

    model = ChurnModel().load()
    if not model.ready:
        print(f"WARNING: model not loaded ({model.load_error}); using fallback rules")

    t0 = time.perf_counter()
    parts, n = [], 0
    for chunk in pd.read_csv(args.input, chunksize=args.chunk_size):
        preds = model.predict(chunk.to_dict("records"))
        chunk = chunk.copy()
        chunk["churn_probability"] = [p.churn_probability for p in preds]
        chunk["churn_prediction"] = [int(p.churn_prediction) for p in preds]
        chunk["fallback_used"] = [p.fallback_used for p in preds]
        chunk["warnings"] = ["; ".join(p.warnings) for p in preds]
        parts.append(chunk)
        n += len(chunk)
    out = pd.concat(parts)
    out.to_csv(args.output, index=False)
    secs = time.perf_counter() - t0
    print(f"Scored {n} rows in {secs:.2f}s ({n / secs:,.0f} rows/s) -> {args.output}")
    print(f"Predicted churners: {out['churn_prediction'].sum()} ({out['churn_prediction'].mean():.1%})")


if __name__ == "__main__":
    main()

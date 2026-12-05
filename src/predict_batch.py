"""Batch scorer: CSV in -> CSV with churn probabilities out.

Usage:
    python -m src.predict_batch --input data/processed/test.csv --output reports/scored.csv
"""
from __future__ import annotations

import argparse
import logging
import time

import pandas as pd

from src.inference import ChurnModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("churn.batch")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--chunk-size", type=int, default=5000)
    args = ap.parse_args()

    model = ChurnModel().load()
    if not model.ready:
        log.warning("model not loaded (%s); using fallback rules", model.load_error)
    else:
        log.info("loaded model %s (threshold %.2f)", model.version, model.threshold)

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
        log.info("scored chunk: %d rows (total %d)", len(chunk), n)
    out = pd.concat(parts)
    out.to_csv(args.output, index=False)
    secs = time.perf_counter() - t0
    log.info("scored %d rows in %.2fs (%s rows/s) -> %s", n, secs, f"{n / secs:,.0f}", args.output)
    log.info("predicted churners: %d (%.1f%%); fallback rows: %d; rows with warnings: %d",
             out["churn_prediction"].sum(), 100 * out["churn_prediction"].mean(),
             out["fallback_used"].sum(), (out["warnings"] != "").sum())


if __name__ == "__main__":
    main()

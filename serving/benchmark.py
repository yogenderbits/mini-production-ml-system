"""Latency / throughput benchmark.

Measures:
  1. End-to-end HTTP latency of /predict (p50/p95/p99), either in-process via
     FastAPI's TestClient (default) or against a running server (--url).
  2. Raw model latency for a single row (no HTTP).
  3. Batch throughput (rows/second) for several batch sizes.

Usage:
    python -m serving.benchmark                       # in-process
    python -m serving.benchmark --url http://localhost:8000 -n 1000
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np
import pandas as pd

from src import config
from src.inference import ChurnModel

SAMPLE = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 95.7, "TotalCharges": 191.4,
}


def pct(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"n": len(a), "mean_ms": round(float(a.mean()), 3),
            "p50_ms": round(float(np.percentile(a, 50)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3),
            "p99_ms": round(float(np.percentile(a, 99)), 3),
            "max_ms": round(float(a.max()), 3)}


def bench_http(n: int, url: str | None, warmup: int = 20) -> dict:
    if url:
        import httpx
        client = httpx.Client(base_url=url, timeout=10)
        post = lambda: client.post("/predict", json=SAMPLE)  # noqa: E731
    else:
        from fastapi.testclient import TestClient
        from serving.app import app
        client = TestClient(app)
        client.__enter__()  # run lifespan -> loads model
        post = lambda: client.post("/predict", json=SAMPLE)  # noqa: E731
    for _ in range(warmup):
        post()
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        r = post()
        times.append((time.perf_counter() - t0) * 1000)
        r.raise_for_status()
    return pct(times)


def bench_model(n: int) -> tuple[dict, dict]:
    model = ChurnModel().load()
    for _ in range(20):
        model.predict([SAMPLE])
    single = []
    for _ in range(n):
        t0 = time.perf_counter()
        model.predict([SAMPLE])
        single.append((time.perf_counter() - t0) * 1000)

    ref = config.REFERENCE_PATH
    base = pd.read_csv(ref).to_dict("records") if ref.exists() else [SAMPLE]
    throughput = {}
    for size in (1, 10, 100, 1000):
        rows = (base * (size // len(base) + 1))[:size]
        runs = []
        for _ in range(5):
            t0 = time.perf_counter()
            model.predict(rows)
            runs.append(time.perf_counter() - t0)
        throughput[f"batch_{size}"] = round(size / statistics.median(runs), 1)
    return pct(single), throughput


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=500)
    ap.add_argument("--url", default=None, help="benchmark a running server instead")
    args = ap.parse_args()

    http = bench_http(args.n, args.url)
    model_lat, throughput = bench_model(args.n)
    out = {"mode": args.url or "in-process TestClient", "http_predict": http,
           "model_only_single_row": model_lat, "throughput_rows_per_sec": throughput}
    print(json.dumps(out, indent=2))
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORT_DIR / "benchmark.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

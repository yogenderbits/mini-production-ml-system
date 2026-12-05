# Mini Production ML System — Telco Customer Churn

End-to-end churn prediction system: leakage-free preprocessing, baseline vs.
imbalance-aware models, a serialized sklearn pipeline, a FastAPI service with
Pydantic validation, a batch scorer, latency benchmarking, drift monitoring
(PSI / KS) and a rule-based fallback.

- **Use case:** A — customer churn (online scoring + batch)
- **Dataset:** IBM Telco Customer Churn (7,043 customers, ~26.5% churn) — see [data/README.md](data/README.md)
- **Stack:** Python 3.12, pandas, scikit-learn, FastAPI, Pydantic v2, pytest

## Architecture

```mermaid
flowchart LR
    A[Raw CSV] --> B[clean<br/>TotalCharges→numeric]
    B --> C[Stratified split<br/>60/20/20]
    C -->|train| D[Pipeline.fit<br/>impute+scale+one-hot → model]
    C -->|val| E[Model selection PR-AUC<br/>threshold tuning F2]
    D --> E --> F[(artifacts/<br/>model.joblib<br/>metadata.json<br/>reference_sample.csv)]
    C -->|test| G[evaluate.py<br/>reports/metrics.md]
    F --> H[FastAPI /predict]
    F --> I[predict_batch.py]
    H --> J[monitoring.py<br/>PSI / KS vs reference]
    H -. model error .-> K[Rule-based fallback]
```

## Quickstart

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt          # or: pip install -r requirements.txt

python -m src.data_pipeline --download      # fetch dataset
python -m src.data_pipeline                 # clean + split -> data/processed/
python -m src.train                         # train, select, tune, save artifacts/
python -m src.evaluate                      # test metrics -> reports/
pytest                                      # unit + API tests (offline, synthetic data)
```

### Online serving

```bash
uvicorn serving.app:app --port 8000         # docs at http://localhost:8000/docs

curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict -H 'content-type: application/json' -d '{
  "gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":2,
  "PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic",
  "OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No",
  "StreamingTV":"Yes","StreamingMovies":"Yes","Contract":"Month-to-month",
  "PaperlessBilling":"Yes","PaymentMethod":"Electronic check",
  "MonthlyCharges":95.7,"TotalCharges":191.4}'
```

Response:

```json
{"churn_probability": 0.83, "churn_prediction": true, "threshold": 0.42,
 "model_version": "20261205120000", "fallback_used": false, "warnings": []}
```

`POST /predict/batch` accepts `{"records": [...]}` (1–1000 rows).

### Docker

Multi-stage image (`python:3.12-slim`, pinned deps in a venv, non-root user,
`HEALTHCHECK` on `/health`, trained artifacts baked in).

```bash
docker build -t telco-churn:latest .
docker run --rm -p 8000:8000 telco-churn:latest        # serve
docker run --rm telco-churn:latest python -m pytest -p no:cacheprovider   # tests in image
```

With Compose (mounts `data/`, `reports/`, `artifacts/`):

```bash
docker compose up -d api                 # serve on :8000 (model mounted read-only)
docker compose run --rm train            # download data, retrain, evaluate
docker compose run --rm batch            # batch-score data/processed/test.csv
docker compose run --rm monitor          # drift report
docker compose run --rm tests            # pytest inside the container
```

Swap model versions without rebuilding by mounting another artifacts folder
over `/app/artifacts`; set `WEB_CONCURRENCY` to change the number of uvicorn workers.

### Batch scoring, benchmark, monitoring

```bash
python -m src.predict_batch --input data/processed/test.csv --output reports/scored.csv
python -m serving.benchmark -n 1000                       # p50/p95/p99 + rows/s
python -m serving.benchmark --url http://localhost:8000   # against a live server
python -m src.monitoring --current data/processed/test.csv                   # no drift
python -m src.monitoring --current data/processed/test.csv --simulate-drift  # drift
```

## Results (test set, n = 1,409, churn rate 26.5%)

| Model (selected on validation PR-AUC) | ROC-AUC | PR-AUC | Threshold | Precision | Recall | F2 |
|---|---|---|---|---|---|---|
| Majority-class baseline | 0.500 | 0.265 | – | – | 0.000 | – |
| Logistic regression, balanced weights | 0.843 | 0.633 | 0.50 | 0.506 | 0.783 | 0.706 |
| ↳ same model, tuned threshold | 0.843 | 0.633 | **0.30** | 0.435 | **0.933** | **0.759** |

Full tables: `reports/metrics.md`; curves: `reports/curves.png`.

Serving performance (Apple M4 Pro, in-process, 1,000 requests): `/predict`
p50 **4.0 ms**, p95 **4.2 ms**, p99 **4.9 ms**; batch throughput ≈ **39k rows/s**
at batch size 1,000 (`reports/benchmark.json`). Same request over real HTTP to the
Docker container (Colima, 2 uvicorn workers): p50 **4.2 ms**, p95 **4.6 ms**, p99 **5.4 ms**
(`reports/benchmark_docker.json`).

Drift check: test split vs. training reference → 0 alerts; simulated drift
(+20% `MonthlyCharges`) → `MonthlyCharges` PSI 1.48 (ALERT), retrain recommended.

## Design decisions (maps to assignment phases)

| Phase | Decision |
|---|---|
| 1. Formulation | Binary classification: will a customer churn? Online scoring for CRM screens, batch for weekly retention campaigns. |
| 1. Leakage | `customerID` dropped; split before any fitting; all imputation/scaling/encoding inside the sklearn `Pipeline`, so statistics come from training rows only (tested in `tests/test_pipeline.py`). |
| 2. Baseline | Majority-class `DummyClassifier` and plain logistic regression. |
| 2. Imbalance | `class_weight="balanced"` + decision threshold tuned on validation to maximise F2 (recall weighted ×2: missing a churner costs more than an unneeded offer). |
| 2. Metrics | PR-AUC for model selection (threshold-free, imbalance-aware), ROC-AUC, precision/recall/F1/F2 at the tuned threshold. Accuracy reported but not used. |
| 2. Artifacts | One `joblib` file holding preprocessing + model, plus `metadata.json` (version, threshold, features, validation scores, library versions). |
| 3. Serving | FastAPI, model loaded once at startup, Pydantic v2 request validation (ranges, extra fields forbidden), latency header `X-Process-Time-ms`. |
| 4. Robustness | Missing → imputed + warning; unseen category → ignored by encoder + warning; out-of-range numerics → clipped to the training range (bounds learned on train only) + warning; > 50% of features missing, impossible values or malformed JSON → HTTP 422. |
| 4. Fallback | If the model fails to load or score, a transparent business rule (contract, tenure, payment method, fibre) is used, flagged `fallback_used: true`; `/health` reports `degraded`. |
| 4. Monitoring | PSI per feature (OK < 0.10 ≤ WARN ≤ 0.25 < ALERT), KS test on numerics (p < 0.01). Retrain when any feature is ALERT, ≥ 3 are WARN, or PR-AUC drops > 0.05 once churn labels arrive. |

## Repository layout

```
mini-production-ml-system/
├── README.md
├── requirements.in / requirements.txt   # top-level deps / fully pinned lock
├── Dockerfile, docker-compose.yml, .dockerignore
├── data/                # README + download; raw CSV git-ignored
├── artifacts/           # model.joblib, metadata.json, reference_sample.csv
├── reports/             # metrics.md/json, curves.png, benchmark.json, drift_report.json
├── src/
│   ├── config.py        # paths, feature schema, thresholds
│   ├── data_pipeline.py # load, clean, split, preprocessing ColumnTransformer
│   ├── train.py         # baselines + candidates, selection, threshold tuning
│   ├── evaluate.py      # test-set metrics and plots
│   ├── inference.py     # shared scoring, warnings, fallback
│   ├── predict_batch.py # batch CLI scorer
│   └── monitoring.py    # PSI / KS drift report
├── serving/
│   ├── app.py           # FastAPI: /health, /predict, /predict/batch
│   ├── schemas.py       # Pydantic contracts
│   └── benchmark.py     # latency percentiles + throughput
└── tests/               # pipeline, schema, API, fallback tests
```

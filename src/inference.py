"""Shared inference logic used by both the API and the batch scorer.

Robustness behaviour:
  * Missing values  -> imputed by the pipeline (median / most frequent).
  * Unseen category -> one-hot encoder ignores it (all zeros); a warning is returned.
  * Outliers        -> flagged when outside the training range; still scored.
  * Model failure   -> rule-based fallback score, `fallback_used=True`.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config
from src.data_pipeline import to_frame

log = logging.getLogger("churn.inference")

# Simple business-rule fallback (from churn EDA: month-to-month contracts,
# short tenure and electronic-check payment are the strongest risk signals).
FALLBACK_THRESHOLD = 0.5


def fallback_score(row: pd.Series) -> float:
    s = 0.15
    if row.get("Contract") == "Month-to-month":
        s += 0.25
    tenure = row.get("tenure")
    if pd.notna(tenure) and tenure < 12:
        s += 0.2
    if row.get("PaymentMethod") == "Electronic check":
        s += 0.1
    if row.get("InternetService") == "Fiber optic":
        s += 0.1
    return float(min(s, 0.95))


@dataclass
class Prediction:
    churn_probability: float
    churn_prediction: bool
    threshold: float
    model_version: str
    fallback_used: bool
    warnings: list[str] = field(default_factory=list)


class ChurnModel:
    def __init__(self, artifact_dir: str | Path | None = None):
        self.artifact_dir = Path(artifact_dir or os.getenv("ML_ARTIFACT_DIR", config.ARTIFACT_DIR))
        self.pipeline = None
        self.metadata: dict = {}
        self.load_error: str | None = None
        self.ranges: dict[str, tuple[float, float]] = {}

    def load(self) -> "ChurnModel":
        try:
            self.pipeline = joblib.load(self.artifact_dir / "model.joblib")
            self.metadata = json.loads((self.artifact_dir / "metadata.json").read_text())
            ref_path = self.artifact_dir / "reference_sample.csv"
            if ref_path.exists():
                ref = pd.read_csv(ref_path)
                self.ranges = {c: (float(ref[c].min()), float(ref[c].max()))
                               for c in config.NUMERIC_FEATURES if c in ref}
            self.load_error = None
            log.info("Loaded model %s", self.version)
        except Exception as exc:  # noqa: BLE001 - surface any load problem via /health
            self.pipeline = None
            self.load_error = f"{type(exc).__name__}: {exc}"
            log.error("Model load failed, fallback mode active: %s", self.load_error)
        return self

    @property
    def ready(self) -> bool:
        return self.pipeline is not None

    @property
    def version(self) -> str:
        return self.metadata.get("model_version", "fallback-rules")

    @property
    def threshold(self) -> float:
        return float(self.metadata.get("threshold", FALLBACK_THRESHOLD))

    def _warnings(self, row: pd.Series) -> list[str]:
        w = []
        for col, known in config.KNOWN_CATEGORIES.items():
            v = row.get(col)
            if pd.isna(v):
                w.append(f"{col}: missing, imputed")
            elif v not in known:
                w.append(f"{col}: unseen category '{v}' ignored by encoder")
        for col in config.NUMERIC_FEATURES:
            v = row.get(col)
            if pd.isna(v):
                w.append(f"{col}: missing, imputed")
            elif col in self.ranges:
                lo, hi = self.ranges[col]
                if v < lo or v > hi:
                    w.append(f"{col}: {v} outside training range [{lo:g}, {hi:g}]")
        return w

    def predict(self, records: list[dict]) -> list[Prediction]:
        df = to_frame(records)
        warns = [self._warnings(r) for _, r in df.iterrows()]
        if self.ready:
            try:
                proba = self.pipeline.predict_proba(df)[:, 1]
                if not np.all(np.isfinite(proba)):
                    raise ValueError("non-finite probability")
                t = self.threshold
                return [Prediction(float(p), bool(p >= t), t, self.version, False, w)
                        for p, w in zip(proba, warns)]
            except Exception as exc:  # noqa: BLE001
                log.exception("Model scoring failed, using fallback: %s", exc)
        return [
            Prediction(fallback_score(r), fallback_score(r) >= FALLBACK_THRESHOLD,
                       FALLBACK_THRESHOLD, "fallback-rules", True, w)
            for (_, r), w in zip(df.iterrows(), warns)
        ]

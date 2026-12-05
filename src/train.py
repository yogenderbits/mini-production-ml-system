"""Train baseline + candidate models, pick the best on validation, tune the
decision threshold, and serialize the full pipeline.

Imbalance handling (~26% churners):
  * `class_weight="balanced"` on the candidate models, and
  * decision-threshold tuning on the validation set (maximize F2, which weights
    recall 2x: a missed churner costs more than an unnecessary retention offer).

Usage:
    python -m src.train
"""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, fbeta_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src import config
from src.data_pipeline import build_preprocessor, clean, load_raw, split, xy

F_BETA = 2.0


def candidates() -> dict[str, object]:
    rs = config.RANDOM_STATE
    return {
        "baseline_majority": DummyClassifier(strategy="most_frequent"),
        "baseline_logreg": LogisticRegression(max_iter=1000),
        "logreg_balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest_balanced": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced",
            n_jobs=-1, random_state=rs,
        ),
        "hist_gb_balanced": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
            class_weight="balanced", random_state=rs,
        ),
    }


def make_pipeline(estimator) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])


def tune_threshold(y_true: np.ndarray, proba: np.ndarray, beta: float = F_BETA) -> tuple[float, float]:
    grid = np.linspace(0.05, 0.95, 91)
    scores = [fbeta_score(y_true, proba >= t, beta=beta, zero_division=0) for t in grid]
    best = int(np.argmax(scores))
    return float(grid[best]), float(scores[best])


def score(y_true, proba, threshold) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        f"f{F_BETA:g}_at_threshold": float(fbeta_score(y_true, proba >= threshold, beta=F_BETA, zero_division=0)),
    }


def train(train_df: pd.DataFrame, val_df: pd.DataFrame, artifact_dir=config.ARTIFACT_DIR) -> dict:
    X_tr, y_tr = xy(train_df)
    X_val, y_val = xy(val_df)

    results, fitted = {}, {}
    for name, est in candidates().items():
        pipe = make_pipeline(est)
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        proba = pipe.predict_proba(X_val)[:, 1]
        results[name] = {**score(y_val, proba, 0.5), "fit_seconds": round(fit_s, 3)}
        fitted[name] = (pipe, proba)
        print(f"{name:24s} val PR-AUC={results[name]['pr_auc']:.3f} "
              f"ROC-AUC={results[name]['roc_auc']:.3f} fit={fit_s:.2f}s")

    # Model selection on validation PR-AUC (threshold-free, imbalance-aware).
    contenders = {k: v for k, v in results.items() if not k.startswith("baseline")}
    best_name = max(contenders, key=lambda k: contenders[k]["pr_auc"])
    best_pipe, best_proba = fitted[best_name]
    threshold, best_f = tune_threshold(y_val, best_proba)
    print(f"Selected {best_name}; tuned threshold={threshold:.2f} (val F{F_BETA:g}={best_f:.3f})")

    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, artifact_dir / "model.joblib")

    # Reference sample of *training* features for drift monitoring.
    X_tr.sample(min(len(X_tr), 2000), random_state=config.RANDOM_STATE).to_csv(
        artifact_dir / "reference_sample.csv", index=False
    )

    metadata = {
        "model_name": best_name,
        "model_version": datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S"),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "threshold": threshold,
        "threshold_objective": f"max F{F_BETA:g} on validation",
        "features": config.FEATURES,
        "numeric_features": config.NUMERIC_FEATURES,
        "categorical_features": config.CATEGORICAL_FEATURES,
        "train_rows": int(len(train_df)),
        "train_churn_rate": float(y_tr.mean()),
        "validation_results": results,
        "validation_best_f_at_threshold": best_f,
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
    }
    (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Saved model + metadata to {artifact_dir}")
    return metadata


def main() -> None:
    df = clean(load_raw())
    train_df, val_df, _ = split(df)
    train(train_df, val_df)


if __name__ == "__main__":
    main()

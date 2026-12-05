"""Evaluate the saved pipeline on the untouched test split.

Writes reports/metrics.json, reports/metrics.md (tables for the PDF report)
and PR / ROC curve images.

Usage:
    python -m src.evaluate
"""
from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    PrecisionRecallDisplay, RocCurveDisplay, accuracy_score,
    average_precision_score, confusion_matrix, f1_score, fbeta_score,
    precision_score, recall_score, roc_auc_score,
)

from src import config  # noqa: E402
from src.data_pipeline import clean, load_raw, split, xy  # noqa: E402


def metrics_at(y, proba, t) -> dict:
    pred = (proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(t), 3),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "f2": float(fbeta_score(y, pred, beta=2, zero_division=0)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def evaluate(test_df, artifact_dir=config.ARTIFACT_DIR, report_dir=config.REPORT_DIR) -> dict:
    model = joblib.load(artifact_dir / "model.joblib")
    meta = json.loads((artifact_dir / "metadata.json").read_text())
    X, y = xy(test_df)
    proba = model.predict_proba(X)[:, 1]

    out = {
        "model_name": meta["model_name"],
        "model_version": meta["model_version"],
        "test_rows": int(len(y)),
        "test_churn_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "at_default_0.5": metrics_at(y, proba, 0.5),
        "at_tuned_threshold": metrics_at(y, proba, meta["threshold"]),
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "metrics.json").write_text(json.dumps(out, indent=2))

    # Markdown tables ready to paste into the PDF report.
    lines = ["## Validation comparison (model selection)", "",
             "| Model | PR-AUC | ROC-AUC | Fit (s) |", "|---|---|---|---|"]
    for name, r in meta["validation_results"].items():
        lines.append(f"| {name} | {r['pr_auc']:.3f} | {r['roc_auc']:.3f} | {r['fit_seconds']:.2f} |")
    lines += ["", f"## Test set ({out['model_name']}, n={out['test_rows']})", "",
              f"ROC-AUC **{out['roc_auc']:.3f}**, PR-AUC **{out['pr_auc']:.3f}** "
              f"(no-skill PR-AUC = churn rate {out['test_churn_rate']:.3f})", "",
              "| Threshold | Precision | Recall | F1 | F2 | TP | FP | FN | TN |",
              "|---|---|---|---|---|---|---|---|---|"]
    for key in ("at_default_0.5", "at_tuned_threshold"):
        m = out[key]
        c = m["confusion"]
        lines.append(f"| {m['threshold']:.2f} | {m['precision']:.3f} | {m['recall']:.3f} | "
                     f"{m['f1']:.3f} | {m['f2']:.3f} | {c['tp']} | {c['fp']} | {c['fn']} | {c['tn']} |")
    (report_dir / "metrics.md").write_text("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    PrecisionRecallDisplay.from_predictions(y, proba, ax=axes[0], name=out["model_name"])
    axes[0].axhline(out["test_churn_rate"], ls="--", c="grey", label="no skill")
    axes[0].legend()
    RocCurveDisplay.from_predictions(y, proba, ax=axes[1], name=out["model_name"])
    axes[1].plot([0, 1], [0, 1], ls="--", c="grey")
    fig.tight_layout()
    fig.savefig(report_dir / "curves.png", dpi=150)
    plt.close(fig)

    print(json.dumps({k: out[k] for k in ("roc_auc", "pr_auc")}, indent=2))
    print(f"Wrote {report_dir / 'metrics.md'} and curves.png")
    return out


def main() -> None:
    _, _, test_df = split(clean(load_raw()))
    evaluate(test_df)


if __name__ == "__main__":
    main()

"""Central configuration: paths, schema of the Telco churn dataset, seeds."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("ML_DATA_DIR", ROOT / "data"))
RAW_CSV = DATA_DIR / "raw" / "Telco-Customer-Churn.csv"
SPLIT_DIR = DATA_DIR / "processed"
ARTIFACT_DIR = Path(os.getenv("ML_ARTIFACT_DIR", ROOT / "artifacts"))
REPORT_DIR = Path(os.getenv("ML_REPORT_DIR", ROOT / "reports"))

MODEL_PATH = ARTIFACT_DIR / "model.joblib"
METADATA_PATH = ARTIFACT_DIR / "metadata.json"
REFERENCE_PATH = ARTIFACT_DIR / "reference_sample.csv"

DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

RANDOM_STATE = 42
TEST_SIZE = 0.20  # held-out test set, touched once in evaluate.py
VAL_SIZE = 0.20   # of the full data; used for model selection + threshold tuning

ID_COL = "customerID"
TARGET = "Churn"

NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Categories seen in the original dataset. Used only to *flag* unseen values
# at serving time; the encoder itself ignores unknowns rather than failing.
KNOWN_CATEGORIES: dict[str, list[str]] = {
    "gender": ["Female", "Male"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "No phone service", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "No internet service", "Yes"],
    "OnlineBackup": ["No", "No internet service", "Yes"],
    "DeviceProtection": ["No", "No internet service", "Yes"],
    "TechSupport": ["No", "No internet service", "Yes"],
    "StreamingTV": ["No", "No internet service", "Yes"],
    "StreamingMovies": ["No", "No internet service", "Yes"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Bank transfer (automatic)", "Credit card (automatic)",
        "Electronic check", "Mailed check",
    ],
}

# Drift thresholds (Population Stability Index)
PSI_WARN = 0.10
PSI_ALERT = 0.25
KS_PVALUE_ALERT = 0.01

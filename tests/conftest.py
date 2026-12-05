"""Test fixtures: a small synthetic Telco-like dataset and a model trained on it,
so tests run offline without the real CSV."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config


def make_synthetic(n: int = 800, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pick = lambda col: rng.choice(config.KNOWN_CATEGORIES[col], n)  # noqa: E731
    df = pd.DataFrame({c: pick(c) for c in config.CATEGORICAL_FEATURES})
    df.insert(0, "customerID", [f"C{i:05d}" for i in range(n)])
    df["SeniorCitizen"] = rng.integers(0, 2, n)
    df["tenure"] = rng.integers(0, 73, n)
    df["MonthlyCharges"] = rng.uniform(18, 120, n).round(2)
    total = (df["tenure"] * df["MonthlyCharges"]).round(2).astype(str)
    total[df["tenure"] == 0] = " "  # mimic the real dataset's blank strings
    df["TotalCharges"] = total
    logit = (-1.2 + 1.5 * (df["Contract"] == "Month-to-month")
             - 0.04 * df["tenure"] + 0.6 * (df["InternetService"] == "Fiber optic"))
    df["Churn"] = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "Yes", "No")
    return df


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    return make_synthetic()


@pytest.fixture(scope="session")
def artifact_dir(tmp_path_factory, raw_df):
    from src.data_pipeline import clean, split
    from src.train import train

    out = tmp_path_factory.mktemp("artifacts")
    train_df, val_df, _ = split(clean(raw_df))
    train(train_df, val_df, artifact_dir=out)
    return out


@pytest.fixture()
def client(artifact_dir, monkeypatch):
    from fastapi.testclient import TestClient
    from serving.app import app

    monkeypatch.setenv("ML_ARTIFACT_DIR", str(artifact_dir))
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def sample() -> dict:
    from serving.benchmark import SAMPLE
    return dict(SAMPLE)

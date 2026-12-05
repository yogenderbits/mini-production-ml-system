"""Data loading, cleaning, leakage-free splitting and the preprocessing pipeline.

Leakage rules enforced here:
  * The split happens on raw, cleaned rows *before* any statistic is learned.
  * Imputation/scaling/encoding live inside a sklearn ColumnTransformer that is
    part of the model Pipeline, so `.fit()` only ever sees training rows.
  * `customerID` is dropped (an identifier, not a feature).

Usage:
    python -m src.data_pipeline --download   # fetch raw CSV into data/raw/
    python -m src.data_pipeline              # clean + split into data/processed/
"""
from __future__ import annotations

import argparse
import urllib.request

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


def download(dest=config.RAW_CSV, url: str = config.DATASET_URL) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)


def load_raw(path=config.RAW_CSV) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.data_pipeline --download` first."
        )
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise cleaning only (no statistics learned from data)."""
    df = df.copy()
    # TotalCharges is stored as text; 11 new customers (tenure 0) have " ".
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    for col in config.CATEGORICAL_FEATURES:
        df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else np.nan)
    if config.TARGET in df.columns and not pd.api.types.is_numeric_dtype(df[config.TARGET]):
        df[config.TARGET] = (df[config.TARGET].astype(str).str.strip() == "Yes").astype(int)
    df = df.drop_duplicates(subset=config.ID_COL) if config.ID_COL in df else df
    return df


def split(df: pd.DataFrame, random_state: int = config.RANDOM_STATE):
    """Stratified train / validation / test split (60 / 20 / 20).

    The dataset has no event timestamps, so a stratified random split is used;
    stratification keeps the ~26% churn rate identical in every partition.
    """
    train_val, test = train_test_split(
        df, test_size=config.TEST_SIZE, stratify=df[config.TARGET],
        random_state=random_state,
    )
    val_frac = config.VAL_SIZE / (1 - config.TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=val_frac, stratify=train_val[config.TARGET],
        random_state=random_state,
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def xy(df: pd.DataFrame):
    return df[config.FEATURES], df[config.TARGET].to_numpy()


class ClipToTrainRange(BaseEstimator, TransformerMixin):
    """Clip numeric features to the [min, max] range seen in *training* data.

    Bounds are learned in `fit` (training rows only), so this is leakage-free.
    Prevents extreme serving-time outliers (e.g. MonthlyCharges=5000) from
    being extrapolated linearly into nonsensical scores.
    """

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_ = np.nanmin(X, axis=0)
        self.upper_ = np.nanmax(X, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clip", ClipToTrainRange()),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, config.NUMERIC_FEATURES),
        ("cat", categorical, config.CATEGORICAL_FEATURES),
    ])


def to_frame(records: list[dict]) -> pd.DataFrame:
    """Turn API/batch records into a frame with the training column order."""
    df = pd.DataFrame.from_records(records)
    for col in config.FEATURES:
        if col not in df:
            df[col] = np.nan
    df = df[config.FEATURES].copy()
    for col in config.NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in config.CATEGORICAL_FEATURES:
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="fetch the raw CSV")
    args = ap.parse_args()
    if args.download:
        download()
        return
    df = clean(load_raw())
    train, val, test = split(df)
    config.SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(config.SPLIT_DIR / f"{name}.csv", index=False)
        print(f"{name:5s}: {len(part):5d} rows, churn rate {part[config.TARGET].mean():.3f}")
    assert not set(train[config.ID_COL]) & set(test[config.ID_COL]), "ID overlap!"


if __name__ == "__main__":
    main()

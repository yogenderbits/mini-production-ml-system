import numpy as np
import pandas as pd

from src import config
from src.data_pipeline import build_preprocessor, clean, split, xy
from src.monitoring import drift_report, psi_numeric, simulate_drift


def test_clean_coerces_blank_total_charges(raw_df):
    df = clean(raw_df)
    assert df["TotalCharges"].dtype.kind == "f"
    assert df.loc[df["tenure"] == 0, "TotalCharges"].isna().all()
    assert set(df["Churn"].unique()) <= {0, 1}


def test_split_is_disjoint_and_stratified(raw_df):
    train, val, test = split(clean(raw_df))
    ids = [set(p[config.ID_COL]) for p in (train, val, test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert len(train) + len(val) + len(test) == len(raw_df)
    rates = [p[config.TARGET].mean() for p in (train, val, test)]
    assert max(rates) - min(rates) < 0.05


def test_preprocessor_fit_on_train_only(raw_df):
    train, _, test = split(clean(raw_df))
    pre = build_preprocessor().fit(xy(train)[0])
    scaler_mean = pre.named_transformers_["num"].named_steps["scale"].mean_
    imputed_train = pre.named_transformers_["num"].named_steps["impute"].statistics_
    assert np.allclose(imputed_train, train[config.NUMERIC_FEATURES].median().to_numpy())
    assert scaler_mean.shape == (len(config.NUMERIC_FEATURES),)
    # transforming test must not error and must keep row count
    assert pre.transform(xy(test)[0]).shape[0] == len(test)


def test_preprocessor_handles_unseen_category(raw_df):
    train, _, test = split(clean(raw_df))
    pre = build_preprocessor().fit(xy(train)[0])
    X = xy(test)[0].copy()
    X.loc[X.index[0], "Contract"] = "Five year"
    assert pre.transform(X).shape[0] == len(X)


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(0, 1, 5000))
    assert psi_numeric(ref, pd.Series(rng.normal(0, 1, 5000))) < config.PSI_WARN
    assert psi_numeric(ref, pd.Series(rng.normal(1, 1, 5000))) > config.PSI_ALERT


def test_drift_report_flags_simulated_drift(raw_df):
    df = clean(raw_df)
    stable = drift_report(df, df)
    assert stable["n_alert"] == 0 and not stable["retrain_recommended"]
    drifted = drift_report(df, simulate_drift(df))
    assert drifted["retrain_recommended"]

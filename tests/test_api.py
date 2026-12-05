import pytest
from pydantic import ValidationError

from serving.schemas import BatchRequest, CustomerFeatures


# ---------- schema validation ----------

def test_schema_accepts_valid(sample):
    assert CustomerFeatures(**sample).tenure == 2


@pytest.mark.parametrize("field,value", [
    ("tenure", -1), ("MonthlyCharges", -5), ("SeniorCitizen", 2), ("tenure", "abc"),
])
def test_schema_rejects_invalid(sample, field, value):
    sample[field] = value
    with pytest.raises(ValidationError):
        CustomerFeatures(**sample)


def test_schema_rejects_unknown_field(sample):
    sample["customerID"] = "X"
    with pytest.raises(ValidationError):
        CustomerFeatures(**sample)


def test_batch_limits():
    with pytest.raises(ValidationError):
        BatchRequest(records=[])


# ---------- API ----------

def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is True


def test_predict(client, sample):
    r = client.post("/predict", json=sample)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["fallback_used"] is False
    assert body["warnings"] == []
    assert "X-Process-Time-ms" in r.headers


def test_predict_missing_values_are_imputed(client, sample):
    del sample["TotalCharges"]
    sample["Contract"] = None
    body = client.post("/predict", json=sample).json()
    assert body["fallback_used"] is False
    assert any("TotalCharges" in w for w in body["warnings"])


def test_predict_unseen_category_warns(client, sample):
    sample["PaymentMethod"] = "Crypto"
    r = client.post("/predict", json=sample)
    assert r.status_code == 200
    assert any("unseen category" in w for w in r.json()["warnings"])


def test_predict_outlier_warns(client, sample):
    sample["MonthlyCharges"] = 5000
    body = client.post("/predict", json=sample).json()
    assert any("outside training range" in w for w in body["warnings"])


def test_predict_malformed_returns_422(client, sample):
    sample["tenure"] = -3
    assert client.post("/predict", json=sample).status_code == 422
    assert client.post("/predict", content="not json",
                       headers={"content-type": "application/json"}).status_code == 422


def test_batch(client, sample):
    r = client.post("/predict/batch", json={"records": [sample, sample]})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 2


def test_fallback_when_model_missing(tmp_path, monkeypatch, sample):
    from fastapi.testclient import TestClient
    from serving.app import app

    monkeypatch.setenv("ML_ARTIFACT_DIR", str(tmp_path))  # empty dir
    with TestClient(app) as c:
        health = c.get("/health").json()
        assert health["status"] == "degraded" and not health["model_loaded"]
        body = c.post("/predict", json=sample).json()
        assert body["fallback_used"] is True
        assert body["model_version"] == "fallback-rules"


def test_mostly_empty_record_rejected(client):
    assert client.post("/predict", json={}).status_code == 422
    assert client.post("/predict", json={"tenure": 5, "Contract": "One year"}).status_code == 422


def test_extreme_outlier_is_clipped_not_extrapolated(client, sample):
    base = client.post("/predict", json=sample).json()["churn_probability"]
    sample["MonthlyCharges"] = 5000
    body = client.post("/predict", json=sample).json()
    assert any("outside training range" in w for w in body["warnings"])
    # clipped to the training max (~118.75) -> close to the in-range score, not ~0
    assert abs(body["churn_probability"] - base) < 0.2

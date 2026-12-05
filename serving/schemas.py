"""Pydantic request/response contracts for the churn API.

Design choice: categorical fields are free strings (not Literal enums) so an
unseen category is *scored with a warning* rather than rejected; numeric fields
are range-checked so physically impossible values return HTTP 422.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_MISSING_FRACTION = 0.5


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra={
            "example": {
                "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
                "Dependents": "No", "tenure": 2, "PhoneService": "Yes",
                "MultipleLines": "No", "InternetService": "Fiber optic",
                "OnlineSecurity": "No", "OnlineBackup": "No",
                "DeviceProtection": "No", "TechSupport": "No",
                "StreamingTV": "Yes", "StreamingMovies": "Yes",
                "Contract": "Month-to-month", "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check", "MonthlyCharges": 95.7,
                "TotalCharges": 191.4,
            }
        },
    )

    gender: Optional[str] = Field(None, max_length=32)
    SeniorCitizen: Optional[int] = Field(None, ge=0, le=1)
    Partner: Optional[str] = Field(None, max_length=32)
    Dependents: Optional[str] = Field(None, max_length=32)
    tenure: Optional[float] = Field(None, ge=0, le=600, description="months")
    PhoneService: Optional[str] = Field(None, max_length=32)
    MultipleLines: Optional[str] = Field(None, max_length=32)
    InternetService: Optional[str] = Field(None, max_length=32)
    OnlineSecurity: Optional[str] = Field(None, max_length=32)
    OnlineBackup: Optional[str] = Field(None, max_length=32)
    DeviceProtection: Optional[str] = Field(None, max_length=32)
    TechSupport: Optional[str] = Field(None, max_length=32)
    StreamingTV: Optional[str] = Field(None, max_length=32)
    StreamingMovies: Optional[str] = Field(None, max_length=32)
    Contract: Optional[str] = Field(None, max_length=32)
    PaperlessBilling: Optional[str] = Field(None, max_length=32)
    PaymentMethod: Optional[str] = Field(None, max_length=64)
    MonthlyCharges: Optional[float] = Field(None, ge=0, le=10_000)
    TotalCharges: Optional[float] = Field(None, ge=0, le=1_000_000)

    @model_validator(mode="after")
    def enough_fields(self) -> "CustomerFeatures":
        """Imputation is for the odd gap, not for scoring an empty record."""
        values = self.model_dump()
        missing = sum(v is None for v in values.values())
        if missing > MAX_MISSING_FRACTION * len(values):
            raise ValueError(
                f"{missing} of {len(values)} features missing; at most "
                f"{int(MAX_MISSING_FRACTION * 100)}% may be missing"
            )
        return self


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: list[CustomerFeatures] = Field(..., min_length=1, max_length=1000)


class PredictionResponse(BaseModel):
    churn_probability: float = Field(..., ge=0, le=1)
    churn_prediction: bool
    threshold: float
    model_version: str
    fallback_used: bool
    warnings: list[str] = []


class BatchResponse(BaseModel):
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    model_name: Optional[str] = None
    threshold: float
    detail: Optional[str] = None

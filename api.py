from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .features import apply_feature_schema, engineer_features

ARTIFACT_PATH = Path("artifacts/fraud_model.joblib")
if not ARTIFACT_PATH.exists():
    raise RuntimeError(f"Model artifact not found at {ARTIFACT_PATH}. Run src/train.py first.")

bundle = joblib.load(ARTIFACT_PATH)
model = bundle["model"]
schema = bundle["schema"]
threshold = float(bundle["threshold"])
raw_columns = schema["raw_input_columns"]

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="LightGBM risk scoring using the ULB anonymized credit-card dataset.",
    version="2.0.0",
)


class TransactionRequest(BaseModel):
    transaction: dict[str, Any] = Field(
        ...,
        description="Transaction fields: Time, V1-V28, and Amount.",
        examples=[{"Time": 10000, "V1": -1.2, "V2": 0.4, "Amount": 125.5}],
    )


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True, "model": "LightGBM"}


@app.post("/predict")
def predict(request: TransactionRequest):
    try:
        raw = pd.DataFrame([request.transaction]).reindex(columns=raw_columns)
        features = apply_feature_schema(engineer_features(raw), schema)
        probability = float(model.predict_proba(features)[0, 1])
        decision = "REVIEW" if probability >= threshold else "LOW_RISK"
        return {
            "fraud_probability": round(probability, 6),
            "decision": decision,
            "threshold": round(threshold, 6),
            "model": "LightGBM",
            "note": "Demonstration score only; not a real payment authorization decision.",
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to score transaction: {exc}") from exc

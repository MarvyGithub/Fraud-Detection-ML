"""
Pydantic schemas for the fraud detection API.

These define the exact shape of data the /predict endpoint accepts and returns.
FastAPI uses these to auto-validate incoming requests and auto-generate API docs.
"""

from pydantic import BaseModel, Field


class TransactionRequest(BaseModel):
    """
    A single transaction, already in the PCA-transformed + preprocessed form
    our model was trained on (see 02_Preprocessing.ipynb).

    Field names match exactly what X_train/X_test columns were named —
    this isn't a coincidence, it's required: the model expects the same
    column names/order it was trained on.
    """
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Time_scaled: float
    Amount_scaled: float
    is_early_morning: int = Field(..., ge=0, le=1)  # must be exactly 0 or 1


class PredictionResponse(BaseModel):
    """
    What we send back after scoring a transaction.

    fraud_probability: raw model score (0.0-1.0), lets downstream systems
                        apply their own threshold if they want.
    is_fraud: the actual decision, using our default 0.5 threshold
              (see README for why this is a business decision, not fixed).
    risk_level: human-readable band, useful for a dashboard/analyst.
    """
    fraud_probability: float
    is_fraud: bool
    risk_level: str
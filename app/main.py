"""
FastAPI app serving the fraud-detection model.

The model is loaded once at startup (not per-request) and kept in memory,
since loading from the MLflow registry is too slow to repeat on every call.
"""

from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
import pandas as pd

from app.schemas import TransactionRequest, PredictionResponse
from app.model_loader import load_model
import time as time_module  # named differently to avoid clashing with anything else
from monitoring.logger import log_prediction, get_stats

# Column order must exactly match what the model was trained on
# (see 02_Preprocessing.ipynb: is_early_morning was created before
# Time_scaled/Amount_scaled, so that's the order the model expects)
EXPECTED_COLUMN_ORDER = [
    'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10',
    'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20',
    'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28',
    'is_early_morning', 'Time_scaled', 'Amount_scaled'
]


# Holds the loaded model in memory once startup has run.
# Using a dict (not a bare global) makes it easy to reference from
# inside the endpoint function below without extra 'global' declarations.
ml_model = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once when the app starts up
    ml_model["model"] = load_model()
    print("Model loaded and ready.")
    yield
    # Runs once when the app shuts down (nothing to clean up here for now)
    ml_model.clear()


app = FastAPI(title="Real-Time Fraud Detection API", lifespan=lifespan)


def get_risk_level(probability: float) -> str:
    """
    Converts a raw probability into a human-readable band.
    Thresholds here (0.3, 0.7) are a reasonable starting split, not
    something derived from a specific business requirement yet —
    worth revisiting the same way the 0.5 decision threshold is.
    """
    if probability < 0.3:
        return "low"
    elif probability < 0.7:
        return "medium"
    else:
        return "high"


@app.get("/")
def health_check():
    """Basic endpoint to confirm the API is running and the model is loaded."""
    return {
        "status": "ok",
        "model_loaded": "model" in ml_model
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: TransactionRequest):
    if "model" not in ml_model:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    start_time = time_module.perf_counter()

    input_df = pd.DataFrame([transaction.model_dump()])
    input_df = input_df[EXPECTED_COLUMN_ORDER]

    prediction = ml_model["model"].predict(input_df)
    fraud_probability = float(prediction[0])
    is_fraud = fraud_probability >= 0.5
    risk_level = get_risk_level(fraud_probability)

    latency_ms = (time_module.perf_counter() - start_time) * 1000

    log_prediction(
        input_data=transaction.model_dump(),
        fraud_probability=fraud_probability,
        is_fraud=is_fraud,
        risk_level=risk_level,
        latency_ms=latency_ms
    )

    return PredictionResponse(
        fraud_probability=fraud_probability,
        is_fraud=is_fraud,
        risk_level=risk_level
    )

@app.get("/stats")
def stats():
    """Returns a summary of all predictions made so far, from the monitoring log."""
    return get_stats()
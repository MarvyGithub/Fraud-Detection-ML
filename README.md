# Real-Time Fraud Detection System

A machine learning system that scores credit card transactions for fraud risk in real time, built as Project 2 of a 12-week Applied ML Engineering program.

## What this does

Given a transaction's features, the system returns a fraud probability, a fraud/not-fraud decision, and a risk level (low/medium/high) — in about 15ms per transaction, fast enough for real-time use.

## Live demo

[Add a link here if you deploy it — see "Running it" below for how a client can run it themselves]

## Architecture
Training (train.py) → MLflow Registry → FastAPI (/predict) → Stream Simulator
↓
Monitoring (logs + /stats)

- **Model**: XGBoost, trained with class-weighting to handle severe class imbalance (492 fraud cases out of 284,807 transactions — 0.17%)
- **Experiment tracking**: MLflow, with a SQLite-backed registry
- **Serving**: FastAPI, model loaded once at startup and kept in memory for low-latency predictions
- **Simulated streaming**: a Python script replays transactions one at a time against the live API, mimicking a real transaction feed
- **Monitoring**: every prediction is logged (probability, decision, latency); a `/stats` endpoint summarizes activity
- **Deployment**: fully Dockerized — runs identically on any machine with Docker installed

## Results

| Model | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.06 | 0.91 | 0.11 | 0.71 |
| **XGBoost (class-weighted)** | **0.84** | **0.84** | **0.84** | **0.87** |

The baseline caught 91% of fraud but flagged ~1,400 legitimate transactions as false alarms in the test set — not usable in production. XGBoost catches 82 of 98 fraud cases while raising only 16 false alarms.

## Key design decisions (and why)

- **Class-weighting over SMOTE**: simpler to explain and defend, avoids synthetic-data risk in PCA-transformed feature space
- **Simulated streaming (a Python script) instead of Kafka**: kept focus on ML-serving concepts rather than message-broker infrastructure — a deliberate scope decision, not a limitation of understanding
- **0.5 decision threshold**: left at the default rather than tuned, since the right threshold (bias toward catching more fraud vs. fewer false alarms) is a business decision, not a purely technical one

## Challenges I solved

**Column order mismatch**: XGBoost validates not just column names but their exact order at prediction time. My API's schema declared fields in a different order than the DataFrame the model was trained on, causing a `feature_names mismatch` error. Fixed by explicitly enforcing the training-time column order before every prediction.

**Docker artifact portability**: the API worked perfectly locally but failed inside Docker with "No such artifact" errors. I traced this to the database level and found MLflow had recorded the model's file location as an absolute Windows path (`C:/Users/...`) at training time — which doesn't exist inside a Linux container. I fixed this by writing a standalone `train.py` script and running the actual training step inside Docker itself, so the recorded artifact path became container-native (`/app/mlruns/...`). This means the exact same container now runs identically on any machine, not just mine — which matters because a client should be able to run this without needing my specific setup.

## Running it

Requires only [Docker](https://www.docker.com/products/docker-desktop/) installed.

```bash
git clone [your GitHub link]
cd fraud-detection-realtime
docker compose build
docker compose run --rm fraud-api python train.py   # trains and registers the model
docker compose up                                    # starts the API
```

Then open `http://127.0.0.1:8000/docs` for an interactive API tester, or `http://127.0.0.1:8000/stats` for live monitoring stats.

To see it handle a stream of transactions:
```bash
pip install pandas requests
python simulator/stream_simulator.py
```

## Limitations & future improvements

- Simulated streaming, not a real message broker (Kafka) — a deliberate scope trade-off for this project stage
- Decision threshold fixed at 0.5 — a real deployment would tune this with business stakeholders
- Trained on a public, privacy-anonymized dataset (features already PCA-transformed) — a production system would work with raw transaction features directly

## Tech stack

Python, XGBoost, scikit-learn, MLflow, FastAPI, Docker, pandas

---
Built by [your name] as part of a 12-week Applied ML Engineering Development Program.
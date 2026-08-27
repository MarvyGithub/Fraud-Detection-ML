"""
Simulates a live transaction feed by replaying test-set rows one at a time,
sending each to the running /predict API, and logging the result.

This does NOT use a real message broker (Kafka etc.) — a deliberate choice
made earlier in this project to keep focus on the ML-serving concepts
rather than streaming infrastructure. See README for that reasoning.
"""

import pandas as pd
import requests
import time
import json

API_URL = "http://127.0.0.1:8000/predict"

# Same column order used everywhere else in this project — the API enforces
# this too, but sending it correctly from the start avoids relying on that.
EXPECTED_COLUMN_ORDER = [
    'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10',
    'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20',
    'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28',
    'is_early_morning', 'Time_scaled', 'Amount_scaled'
]


def load_test_transactions(n_legit=15, n_fraud=5):
    """
    Loads a mixed sample of test transactions: mostly legit, with a
    deliberate handful of fraud cases included — since fraud is only
    0.17% of the data, taking the first n rows in order would almost
    certainly show us zero fraud cases, which wouldn't actually test
    anything meaningful about the API's fraud-catching behavior.
    """
    X_test = pd.read_csv('data/X_test.csv')
    y_test = pd.read_csv('data/y_test.csv')
    y_test = y_test.values.ravel()

    legit_indices = [i for i, label in enumerate(y_test) if label == 0][:n_legit]
    fraud_indices = [i for i, label in enumerate(y_test) if label == 1][:n_fraud]

    all_indices = legit_indices + fraud_indices
    # Shuffle so fraud cases don't all appear grouped together at the end,
    # more realistically mimicking how they'd actually arrive interspersed
    import random
    random.seed(42)
    random.shuffle(all_indices)

    sample_X = X_test.iloc[all_indices]
    sample_y = y_test[all_indices]

    return sample_X, sample_y


def send_transaction(row: pd.Series) -> dict:
    """Sends one transaction to the API and returns the parsed response."""
    # Ensure column order matches what the model expects, and convert
    # is_early_morning to a plain int (it may load as float64 from CSV).
    payload = row[EXPECTED_COLUMN_ORDER].to_dict()
    payload['is_early_morning'] = int(payload['is_early_morning'])

    response = requests.post(API_URL, json=payload)
    response.raise_for_status()  # raises an error loudly if the API returns non-200
    return response.json()


def run_simulation(n=20, delay_seconds=1.0):
    sample_X, sample_y = load_test_transactions(n_legit=15, n_fraud=5)
    n = len(sample_X)  # now 20, but derived rather than assumed
    
    correct = 0
    for i in range(len(sample_X)):
        row = sample_X.iloc[i]
        true_label = sample_y[i]

        result = send_transaction(row)
        predicted_label = int(result['is_fraud'])
        match = "✓" if predicted_label == true_label else "✗"

        if predicted_label == true_label:
            correct += 1

        print(
            f"[{i+1}/{n}] "
            f"probability={result['fraud_probability']:.4f}  "
            f"predicted={predicted_label}  actual={true_label}  {match}  "
            f"risk={result['risk_level']}"
        )

        time.sleep(delay_seconds)

    print(f"\nSimulation complete: {correct}/{n} correct ({correct/n*100:.1f}%)")


if __name__ == "__main__":
    run_simulation(n=20, delay_seconds=1.0)
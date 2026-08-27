"""
Trains the fraud detection model and registers it with MLflow.

Run this INSIDE Docker (not via Jupyter/Windows) so that MLflow
records artifact paths relative to the container's filesystem —
this is what makes the resulting model portable to any machine
that runs the same container, which a plain notebook run on
Windows cannot guarantee (see README limitations for why).
"""

import pandas as pd
import numpy as np
import mlflow
import mlflow.xgboost
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score

# --- Load and preprocess (same logic as 01_EDA.ipynb / 02_Preprocessing.ipynb) ---
df = pd.read_csv('data/creditcard.csv')

df['Hour'] = (df['Time'] // 3600) % 24
df['is_early_morning'] = df['Hour'].between(2, 5).astype(int)

scaler = StandardScaler()
df['Time_scaled'] = scaler.fit_transform(df[['Time']])
df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])
df = df.drop(columns=['Time', 'Amount', 'Hour'])

X = df.drop(columns=['Class'])
y = df['Class']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# --- MLflow setup ---
mlflow.set_tracking_uri('sqlite:///mlflow.db')
mlflow.set_experiment('fraud-detection-realtime')

# --- Train XGBoost with class-weighting ---
n_legit = (y_train == 0).sum()
n_fraud = (y_train == 1).sum()
scale_pos_weight = n_legit / n_fraud

with mlflow.start_run(run_name='xgboost_class_weighted_containerized'):
    params = {
        'n_estimators': 200,
        'max_depth': 5,
        'learning_rate': 0.1,
        'scale_pos_weight': scale_pos_weight,
        'eval_metric': 'aucpr',
        'random_state': 42
    }
    mlflow.log_params(params)

    xgb_model = XGBClassifier(**params)
    xgb_model.fit(X_train, y_train)

    y_pred = xgb_model.predict(X_test)
    y_proba = xgb_model.predict_proba(X_test)[:, 1]

    metrics = {
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'pr_auc': average_precision_score(y_test, y_proba)
    }
    mlflow.log_metrics(metrics)
    mlflow.xgboost.log_model(xgb_model, 'model')

    print('Training metrics:', metrics)

    # Register it
    run_id = mlflow.active_run().info.run_id
    model_uri = f'runs:/{run_id}/model'
    registered = mlflow.register_model(model_uri, 'fraud-detector')
    print(f'Registered as: {registered.name}, version {registered.version}')
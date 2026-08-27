"""
Loads the registered fraud-detection model from MLflow's Model Registry.

Kept separate from main.py so the loading logic (and its tracking URI,
model name, and version) is in one place if it ever needs to change.
"""

import mlflow.pyfunc

# Must match exactly what 03_Model_Training_MLflow.ipynb used —
# this is how the app finds the same registry the model was registered in.
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
MODEL_NAME = "fraud-detector"
MODEL_VERSION = "1"  # pinned explicitly rather than "latest" —
                      # avoids the app silently switching models if
                      # someone registers a new version later without
                      # deliberately updating this file


def load_model():
    """
    Connects to the MLflow registry and loads the pinned model version.
    Called once, when the FastAPI app starts up (see main.py) —
    not on every request, since loading is relatively slow.
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    model_uri = f"models:/{MODEL_NAME}/{MODEL_VERSION}"
    model = mlflow.pyfunc.load_model(model_uri)

    return model
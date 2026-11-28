"""Download the final model from MLflow."""
import os

import mlflow
from dotenv import load_dotenv

load_dotenv()

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI"))

run_id = os.getenv("MLFLOW_RUN_ID")

if not run_id:
    raise ValueError("MLFLOW_RUN_ID is not configured in the environment.")

model_path = mlflow.artifacts.download_artifacts(
    run_id=run_id,
    artifact_path="model",
    dst_path="models/final",
)

print(f"Model downloaded to: {model_path}")

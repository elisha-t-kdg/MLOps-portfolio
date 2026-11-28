"""Download the final evaluated version model by its run_id."""
import mlflow

mlflow.set_tracking_uri("http://127.0.0.1:8080")

run_id = "beec9f270b1047ebbb129a7f3d852155"

model_path = mlflow.artifacts.download_artifacts(
    run_id=run_id,
    artifact_path="model",
    dst_path="models/final",
)

print(f"Model downloaded to: {model_path}")

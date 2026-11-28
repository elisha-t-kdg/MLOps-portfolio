"""Upload the trained flower classification model to Hugging Face."""

from huggingface_hub import HfApi

repo_id = "elisha-t-kdg/flower-classifier-mobilenetv2"

api = HfApi()

api.upload_folder(
    folder_path="models/hf_model",
    repo_id=repo_id,
    repo_type="model",
)

print(f"Model uploaded to: https://huggingface.co/{repo_id}")

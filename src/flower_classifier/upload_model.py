"""Upload the trained flower classification model to Hugging Face."""
import os

from dotenv import load_dotenv
from huggingface_hub import HfApi
from hydra import compose, initialize

load_dotenv()

MODEL_REPO = os.getenv("HF_REPO_ID")

api = HfApi()

with initialize(version_base="1.3", config_path="../../conf"):
    cfg = compose(config_name="config")

api.upload_folder(
    folder_path=cfg.paths.hf_model,
    repo_id=MODEL_REPO,
    repo_type="model",
)

print(f"Model uploaded to: https://huggingface.co/{MODEL_REPO}")

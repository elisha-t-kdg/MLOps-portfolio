"""FastAPI application for flower classification."""

import os
from contextlib import asynccontextmanager

import tensorflow as tf
from dotenv import load_dotenv
from fastapi import FastAPI
from huggingface_hub import hf_hub_download

load_dotenv()

MODEL_REPO = os.getenv("HF_REPO_ID")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model when the API starts."""
    if not MODEL_REPO:
        raise ValueError("HF_REPO_ID is not configured in the environment.")

    model_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename="model.keras",
    )

    app.state.model = tf.keras.models.load_model(model_path)

    yield


app = FastAPI(
    title="Flower Classification API",
    lifespan=lifespan,
)


@app.get("/health")
def health_check():
    """Check whether the API is running."""
    return {"status": "healthy"}

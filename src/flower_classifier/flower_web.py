"""FastAPI application for flower classification."""

import os
from contextlib import asynccontextmanager

import numpy as np
import tensorflow as tf
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from huggingface_hub import hf_hub_download
from hydra import compose, initialize
from PIL import Image

load_dotenv()

MODEL_REPO = os.getenv("HF_REPO_ID")

with initialize(version_base="1.3", config_path="../../conf"):
    cfg = compose(config_name="config")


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


@app.get("/", response_class=HTMLResponse)
def upload_page():
    """Show the page where a flower photo can be uploaded."""
    return """
    <html>
        <body>
            <h1>Flower classifier</h1>
            <form action="/predict" method="post" enctype="multipart/form-data">
                <input type="file" name="file" accept="image/*" required>
                <button type="submit">Predict</button>
            </form>
        </body>
    </html>
    """


@app.get("/health")
def health_check():
    """Check whether the API is running."""
    return {"status": "healthy"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Predict the flower class from an uploaded image."""
    try:
        image = Image.open(file.file).convert("RGB")
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file.",
        ) from exc

    image = image.resize((cfg.data.image_width, cfg.data.image_height))

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    predictions = app.state.model.predict(image_array)

    predicted_index = int(np.argmax(predictions[0]))
    confidence = float(predictions[0][predicted_index])

    return {
        "prediction": cfg.data.class_names[predicted_index],
        "confidence": confidence,
    }


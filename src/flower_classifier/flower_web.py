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
    <!DOCTYPE html>
    <html lang="en">
        <head>
            <meta charset="utf-8">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <title>Flower classifier</title>
            <style>
                body {
                    margin: 0;
                    padding: 48px 16px;
                    background: #eef3ec;
                    color: #26352a;
                    font-family: "Segoe UI", system-ui, sans-serif;
                }
                main {
                    max-width: 420px;
                    margin: 0 auto;
                    padding: 32px;
                    background: white;
                    border-radius: 12px;
                }
                h1 { margin: 0 0 8px; font-size: 28px; }
                p { margin: 0 0 24px; line-height: 1.5; }
                input { width: 100%; margin-bottom: 16px; font: inherit; }
                img { width: 100%; margin-bottom: 16px; border-radius: 8px; }
                button {
                    width: 100%;
                    padding: 12px;
                    border: 0;
                    border-radius: 8px;
                    background: #2f6b43;
                    color: white;
                    font: inherit;
                    font-weight: 600;
                    cursor: pointer;
                }
                button:hover { background: #255636; }
                button:disabled { background: #6b7d70; cursor: wait; }
                #result { margin: 24px 0 0; font-size: 20px; font-weight: 600; text-align: center; }
                #result:empty { display: none; }
            </style>
        </head>
        <body>
            <main>
                <h1>Flower classifier</h1>
                <p>Upload a photo of a daisy, dandelion, rose, sunflower or tulip.</p>
                <form action="/predict" method="post" enctype="multipart/form-data">
                    <input type="file" name="file" accept="image/*" aria-label="Flower photo" required>
                    <img id="preview" alt="Your chosen photo" hidden>
                    <button type="submit">Predict</button>
                </form>
                <p id="result" role="status"></p>
            </main>
            <script>
                const form = document.querySelector("form");
                const button = document.querySelector("button");
                const preview = document.getElementById("preview");
                const result = document.getElementById("result");

                // Show the chosen photo and clear the previous result
                form.file.addEventListener("change", () => {
                    const photo = form.file.files[0];
                    preview.hidden = !photo;
                    if (photo) preview.src = URL.createObjectURL(photo);
                    result.textContent = "";
                });

                // Send the photo to /predict and show the answer on this page
                form.addEventListener("submit", async (event) => {
                    event.preventDefault();
                    button.disabled = true;
                    result.textContent = "Looking at your photo...";
                    try {
                        const body = new FormData(form);
                        const response = await fetch("/predict", { method: "POST", body });
                        const data = await response.json();
                        result.textContent = response.ok
                            ? `${data.prediction} (${(data.confidence * 100).toFixed(1)}% sure)`
                            : data.detail;
                    } catch {
                        result.textContent = "Something went wrong. Please try again.";
                    }
                    button.disabled = false;
                });
            </script>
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


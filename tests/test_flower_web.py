import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from flower_classifier.flower_web import app


class FakeModel:
    """Stands in for the real model and always predicts the third class (roses)."""

    def predict(self, images):
        assert images.shape == (1, 180, 180, 3)
        return np.array([[0.05, 0.05, 0.8, 0.05, 0.05]])


@pytest.fixture
def client():
    app.state.model = FakeModel()
    return TestClient(app)


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_predict_returns_flower(client):
    buffer = io.BytesIO()
    Image.new("RGB", (300, 200), "red").save(buffer, format="JPEG")
    response = client.post("/predict", files={"file": ("flower.jpg", buffer.getvalue(), "image/jpeg")})

    assert response.status_code == 200
    assert response.json() == {"prediction": "roses", "confidence": 0.8}


def test_upload_page(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.text.__contains__("<form")


def test_predict_reject_non_image(client):
    response = client.post("/predict", files={"file": ("notes.txt", b"hello", "text/plain")})

    assert response.status_code == 400

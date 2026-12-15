from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app as ml_app


def make_image_bytes(size: tuple[int, int] = (120, 90), fmt: str = "JPEG") -> bytes:
    img = Image.new("RGB", size, color=(80, 160, 60))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture(autouse=True)
def clear_cache_and_env(monkeypatch, tmp_path: Path):
    ml_app._load_onnx_artifacts.cache_clear()
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.delenv("ML_API_KEY", raising=False)
    monkeypatch.delenv("MODEL_IS_SMOKE", raising=False)
    monkeypatch.setenv("MODEL_RUN", "efficientnet_b0")
    yield
    ml_app._load_onnx_artifacts.cache_clear()


def test_health_and_predict_when_model_is_missing():
    client = TestClient(ml_app.app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "model_configured": False,
        "model_loaded": False,
        "model_run": "efficientnet_b0",
    }

    pred = client.post("/predict", files={"image": ("leaf.jpg", make_image_bytes(), "image/jpeg")})
    assert pred.status_code == 503


def test_prepare_image_produces_expected_nchw_shape():
    meta = {
        "img_size": 224,
        "resize": 255,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    }
    tensor = ml_app.prepare_image(make_image_bytes((320, 240)), meta)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32


def test_predict_with_mocked_onnx_session_thresholds_and_api_key(monkeypatch, tmp_path: Path):
    (tmp_path / "model.onnx").write_bytes(b"fake-onnx")
    (tmp_path / "model_meta.json").write_text(
        json.dumps(
            {
                "labels": ["apple__healthy", "tomato__early_blight", "corn__healthy"],
                "img_size": 224,
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
                "resize": 255,
                "temperature": 1.0,
                "threshold": 0.70,
            }
        ),
        encoding="utf-8",
    )

    fake_session = MagicMock()
    fake_input = MagicMock()
    fake_input.name = "image"
    fake_session.get_inputs.return_value = [fake_input]
    fake_session.run.return_value = [np.array([[0.2, 4.0, 0.1]], dtype=np.float32)]

    monkeypatch.setenv("ML_API_KEY", "secret-key-123")
    client = TestClient(ml_app.app)

    with patch.object(ml_app.ort, "InferenceSession", return_value=fake_session):
        assert client.get("/health").status_code == 401
        assert client.get("/health", headers={"X-API-Key": "wrong"}).status_code == 401

        ok_health = client.get("/health", headers={"X-API-Key": "secret-key-123"})
        assert ok_health.status_code == 200
        assert ok_health.json()["model_configured"] is True
        assert ok_health.json()["model_loaded"] is True

        pred = client.post(
            "/predict",
            headers={"X-API-Key": "secret-key-123"},
            files={"image": ("leaf.jpg", make_image_bytes(), "image/jpeg")},
        )
        assert pred.status_code == 200
        body = pred.json()
        assert body["label"] == "tomato__early_blight"
        assert body["confidence"] > 0.9
        assert body["status"] == "completed"
        assert body["model_run"] == "efficientnet_b0"
        assert body["model_is_smoke"] is False
        assert len(body["top_k"]) == 3

        # Below threshold -> needs_review
        fake_session.run.return_value = [np.array([[1.0, 1.2, 1.1]], dtype=np.float32)]
        low_pred = client.post(
            "/predict",
            headers={"X-API-Key": "secret-key-123"},
            files={"image": ("leaf.jpg", make_image_bytes(), "image/jpeg")},
        )
        assert low_pred.status_code == 200
        assert low_pred.json()["status"] == "needs_review"

        # Invalid image -> 400
        bad = client.post(
            "/predict",
            headers={"X-API-Key": "secret-key-123"},
            files={"image": ("bad.jpg", b"not-an-image", "image/jpeg")},
        )
        assert bad.status_code == 400

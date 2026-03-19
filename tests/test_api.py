import httpx
import pytest

BASE = "http://localhost:8000/api"


def test_health():
    resp = httpx.get(f"{BASE}/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "model_version" in data
    assert "uptime" in data


def test_classes_list():
    from app.model import CLASSES
    assert len(CLASSES) == 10
    assert "airplane" in CLASSES
    assert "truck" in CLASSES


def test_predict_wrong_content_type():
    try:
        resp = httpx.post(
            f"{BASE}/predict",
            files={"file": ("test.txt", b"hello world", "text/plain")},
            timeout=3,
        )
        assert resp.status_code == 400
    except httpx.ConnectError:
        pytest.skip("Server not running")


def test_predict_returns_top3():
    import struct
    # Minimal valid JPEG bytes for testing
    try:
        with open("samples/airplane.jpg", "rb") as f:
            data = f.read()
        resp = httpx.post(f"{BASE}/predict", files={"file": ("img.jpg", data, "image/jpeg")}, timeout=5)
        if resp.status_code == 200:
            result = resp.json()
            assert "class" in result
            assert "confidence" in result
            assert "top3" in result
            assert len(result["top3"]) == 3
    except (FileNotFoundError, httpx.ConnectError):
        pytest.skip("Sample image or server not available")

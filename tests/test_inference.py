import json
from hashlib import sha256
from io import BytesIO
from sys import getrefcount
from unittest.mock import Mock, call, patch

import numpy as np
import onnxruntime as ort
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto, helper
from PIL import Image
from scripts.fetch_model import fetch_model

from krishimitra.app import create_app
from krishimitra.config import Settings
from krishimitra.inference import LABELS, OnnxPredictor, preprocess, preprocessing, read_manifest
from krishimitra.scans import _handle

DOWNLOAD_PATH = "/example/fixture/releases/download/v1.0.0/leaf.onnx"
DOWNLOAD_URL = "https://github.com" + DOWNLOAD_PATH


@pytest.fixture
def model(tmp_path):
    def write(logits=(0, 12, 0)):
        tensor = helper.make_tensor("scores", TensorProto.FLOAT, [1, 3], logits)
        graph = helper.make_graph(
            [helper.make_node("Constant", [], ["logits"], value=tensor)],
            "synthetic",
            [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 224, 224])],
            [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 3])],
        )
        data = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
        ).SerializeToString()
        (tmp_path / "leaf.onnx").write_bytes(data)
        labels = json.loads(LABELS.read_bytes())["labels"]
        meta = dict(
            status="approved",
            smoke=False,
            model_version="synthetic",
            model_file="leaf.onnx",
            sha256=sha256(data).hexdigest(),
            labels_sha256=sha256(LABELS.read_text(encoding="utf-8").encode()).hexdigest(),
            labels_file="src/krishimitra/ml/labels.json",
            enabled_crops=["apple"],
            active_class_mapping=[
                dict(labels[index], output_index=i) for i, index in enumerate([0, 3, 4])
            ],
            calibration=dict(temperature=2.0, confidence_threshold=0.45, margin_threshold=0.15),
            preprocessing=preprocessing(),
            input_name="image",
            output_name="logits",
            download_url=DOWNLOAD_URL,
        )
        path = tmp_path / "manifest.json"
        path.write_text(json.dumps(meta))
        return path

    return write


def client_for(path):
    settings = Settings(_env_file=None, environment="test")
    return TestClient(create_app(settings, predictor=OnnxPredictor(path)))


def photo_bytes(color):
    data = BytesIO()
    photo = Image.new("RGB", (224, 224), color or "white")
    if not color:
        photo.paste("green", (50, 50, 170, 170))
    photo.save(data, "PNG")
    data.seek(0)
    return data


def scan(client, crop="", color=None):
    files = {"image": ("leaf.png", photo_bytes(color))}
    return client.post("/api/v1/scans", data={"crop": crop}, files=files)


@pytest.mark.parametrize(
    "logits,status,reason",
    [
        ((0, 12, 0), "healthy", "no_checked_signs"),
        ((12, 0, 0), "possible_disease", "possible_match"),
        ((1, 1, 1), "uncertain", "low_confidence"),
        ((12, 11.9, 0), "uncertain", "small_gap"),
        ((0, 0, 12), "uncertain", "unsupported_crop"),
    ],
)
def test_inference(model, logits, status, reason):
    path = model(logits)
    predictor = OnnxPredictor(path)
    with client_for(path) as client:
        assert client.get("/readyz").status_code == 200
        assert client.get("/api/v1/crops").json() == ["apple"]
        session = predictor.model()[1]
        assert session.get_providers() == ["CPUExecutionProvider"]
        response = scan(client)
        assert session is predictor.model()[1]
    assert response.status_code == 200
    result = response.json()
    assert (result["status"], result["reason"]) == (status, reason)
    assert result["disease"] == ("scab" if status == "possible_disease" else None)
    if status != "uncertain":
        assert result["confidence"] == pytest.approx(np.exp(6) / (np.exp(6) + 2))


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_readiness_rejects_nonfinite_logits(model, value):
    with client_for(model((0, value, 0))) as client:
        invalid = client.post("/api/v1/scans", files={"image": ("leaf.png", b"invalid")})
        for response in (invalid, client.get("/readyz"), scan(client)):
            assert response.status_code == 503
            assert response.json() == {"detail": "Scan model is unavailable."}


@pytest.mark.parametrize("cold_cache", [True, False])
def test_disposes_worker_photo_before_inference_failure(model, monkeypatch, cold_cache):
    predictor = OnnxPredictor(model())
    if not cold_cache:
        predictor.model()
    encoded = photo_bytes(None).getvalue()
    connection = Mock(recv=lambda: (encoded, "image/png", None, None))
    streams = []

    def open_stream(data):
        stream = BytesIO(data)
        streams.append(stream)
        return stream

    references = getrefcount(encoded)
    calls = 0
    run = ort.InferenceSession.run

    def checked_run(session, outputs, inputs):
        nonlocal calls
        assert len(streams) == 1 and streams[0].closed
        assert getrefcount(encoded) == references
        calls += 1
        if cold_cache and calls == 1:
            assert not inputs["image"].any()
            return run(session, outputs, inputs)
        raise RuntimeError("synthetic inference failure")

    monkeypatch.setattr("krishimitra.scans.BytesIO", open_stream)
    monkeypatch.setattr(ort.InferenceSession, "run", checked_run)
    assert _handle(predictor, connection) == (503, "Scan model is unavailable.")
    assert calls == (2 if cold_cache else 1)


@pytest.mark.parametrize(
    "crop,color,reason",
    [
        ("rice", None, "unsupported_crop"),
        ("apple", "white", "blur"),
        ("apple", "black", "dark"),
    ],
)
def test_skips_inference(model, crop, color, reason):
    path = model()
    predictor = OnnxPredictor(path)
    with patch.object(predictor.model()[1], "run") as run:
        predictor.predict(photo_bytes(color), crop=crop, locale=None)
        run.assert_not_called()
    with client_for(path) as client:
        response = scan(client, crop, color)
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "uncertain" and result["reason"] == reason
    assert result["confidence"] is result["disease"] is None
    assert result["action"] == ("choose_supported_crop" if crop == "rice" else "retake_in_daylight")


@pytest.mark.parametrize(
    "issue", ["missing", "digest", "order", "manifest", "smoke", "temperature"]
)
def test_fail_closed(model, issue):
    path = model()
    meta = json.loads(path.read_bytes())
    with client_for(path) as client:
        assert client.get("/readyz").status_code == 200
        if issue == "missing":
            path.with_name("leaf.onnx").unlink()
        elif issue == "digest":
            path.with_name("leaf.onnx").write_bytes(b"bad")
        elif issue == "manifest":
            path.unlink()
        else:
            if issue == "order":
                meta["active_class_mapping"].reverse()
            elif issue == "smoke":
                meta["smoke"] = True
            else:
                meta["calibration"]["temperature"] = 0
            path.write_text(json.dumps(meta))
        for response in (client.get("/readyz"), scan(client)):
            assert response.status_code == 503
            assert response.json() == {"detail": "Scan model is unavailable."}


@pytest.mark.parametrize(
    "indices,crops", [((0, 1, 2), ["apple"]), ((3, 5, 6), ["apple", "cherry"])]
)
def test_rejects_one_sided_apple(model, indices, crops):
    path = model()
    meta = json.loads(path.read_bytes())
    labels = json.loads(LABELS.read_bytes())["labels"]
    meta["active_class_mapping"] = [
        dict(labels[index], output_index=i) for i, index in enumerate(indices)
    ]
    meta["enabled_crops"] = crops
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Invalid enabled crops"):
        read_manifest(path)
    with client_for(path) as client:
        assert client.get("/readyz").status_code == 503
        assert scan(client, "apple").status_code == 503
        assert client.get("/api/v1/crops").json() == []


def test_label_digest_normalizes_only_line_endings(model, tmp_path, monkeypatch):
    path = model()
    lf = LABELS.read_text(encoding="utf-8").encode()
    labels = tmp_path / "labels.json"
    monkeypatch.setattr("krishimitra.inference.LABELS", labels)
    for data in (lf, lf.replace(b"\n", b"\r\n")):
        labels.write_bytes(data)
        assert read_manifest(path).labels_sha256 == sha256(lf).hexdigest()
    # Edit a label outside the active mapping so only the digest catches the change.
    labels.write_bytes(lf.replace(b"Black_rot", b"Black_rot_edit", 1))
    with pytest.raises(ValueError, match="Model contract mismatch"):
        read_manifest(path)


def test_preprocessing():
    photo = Image.new("RGB", (40, 20), "red")
    photo.getexif()[274] = 6
    photo.info["private"] = "fixture"
    pixels, resized = preprocess(photo)
    assert resized.size == (112, 224) and not resized.info
    assert pixels.shape == (1, 3, 224, 224) and pixels.dtype == np.float32
    assert pixels[0, 0, 0, 55] == pytest.approx((128 / 255 - 0.485) / 0.229)
    assert pixels[0, 0, 0, 56] == pytest.approx((1 - 0.485) / 0.229)


def test_accepts_pinned_release_url(model):
    assert read_manifest(model()).download_url == DOWNLOAD_URL


@pytest.mark.parametrize(
    "download_url",
    [
        DOWNLOAD_URL.replace("v1.0.0", "latest"),
        DOWNLOAD_URL.replace("leaf.onnx", "other.onnx"),
        DOWNLOAD_URL.replace("https://", "http://"),
        DOWNLOAD_URL.replace("github.com", "example.org"),
    ],
)
def test_rejects_invalid_release_url(model, download_url):
    path = model()
    meta = json.loads(path.read_bytes())
    path.write_text(json.dumps(dict(meta, download_url=download_url)))
    with pytest.raises(ValueError):
        read_manifest(path)


def test_fetch(model):
    path = model()
    target = path.with_name("leaf.onnx")
    data = target.read_bytes()
    target.write_bytes(b"old")
    with patch("scripts.fetch_model.HTTPSConnection") as connection:
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.read.side_effect = [b"bad", b"", data, b""]
        with pytest.raises(ValueError):
            fetch_model(path)
        assert target.read_bytes() == b"old"
        fetch_model(path)
        assert target.read_bytes() == data
        connection.reset_mock()
        path.unlink()
        with pytest.raises(FileNotFoundError):
            fetch_model(path)
        connection.assert_not_called()


def test_fetch_follows_release_redirect(model):
    path = model()
    target = path.with_name("leaf.onnx")
    data = target.read_bytes()
    target.unlink()
    with patch("scripts.fetch_model.HTTPSConnection") as connection:
        initial, asset = Mock(), Mock()
        connection.side_effect = [initial, asset]
        redirect = initial.getresponse.return_value
        redirect.status = 302
        redirect.getheader.return_value = "https://objects.githubusercontent.com/asset?fixture=1"
        response = asset.getresponse.return_value
        response.status = 200
        response.read.side_effect = [data, b""]
        fetch_model(path)
        assert connection.call_args_list == [
            call("github.com", timeout=30),
            call("objects.githubusercontent.com", timeout=30),
        ]
        initial.request.assert_called_once_with("GET", DOWNLOAD_PATH)
        asset.request.assert_called_once_with("GET", "/asset?fixture=1")
    assert target.read_bytes() == data


@pytest.mark.parametrize(
    "location", ["https://example.org/asset", "http://objects.githubusercontent.com/asset"]
)
def test_fetch_rejects_untrusted_redirect(model, location):
    path = model()
    target = path.with_name("leaf.onnx")
    original = target.read_bytes()
    with patch("scripts.fetch_model.HTTPSConnection") as connection:
        redirect = connection.return_value.getresponse.return_value
        redirect.status = 302
        redirect.getheader.return_value = location
        with pytest.raises(ValueError, match="Untrusted download URL"):
            fetch_model(path)
        connection.assert_called_once_with("github.com", timeout=30)
    assert target.read_bytes() == original


def test_fetch_stops_after_two_redirects(model):
    with patch("scripts.fetch_model.HTTPSConnection") as connection:
        redirect = connection.return_value.getresponse.return_value
        redirect.status = 302
        redirect.getheader.return_value = "https://release-assets.githubusercontent.com/asset"
        with pytest.raises(ValueError, match="Invalid download redirect"):
            fetch_model(model())
        assert connection.call_args_list == [
            call("github.com", timeout=30),
            call("release-assets.githubusercontent.com", timeout=30),
            call("release-assets.githubusercontent.com", timeout=30),
        ]

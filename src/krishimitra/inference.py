import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import BinaryIO, Literal, Self

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field, model_validator

from krishimitra.scans import Prediction

MANIFEST = Path("model/manifest.json")
LABELS = Path(__file__).parent / "ml/labels.json"
MAX_MODEL_BYTES = 128 * 1024 * 1024
LABELS_FILE = "src/krishimitra/ml/labels.json"
SIZE = 224
PADDING = (128, 128, 128)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def preprocessing():
    return {
        "exif_transpose": True,
        "color_mode": "RGB",
        "resize": {
            "mode": "letterbox",
            "width": SIZE,
            "height": SIZE,
            "interpolation": "bilinear",
            "rounding": "nearest_half_up",
            "padding": {"alignment": "center_floor", "rgb": list(PADDING)},
        },
        "dtype": "float32",
        "layout": "NCHW",
        "scale_divisor": 255,
        "mean": list(MEAN),
        "std": list(STD),
    }


def preprocess(image: Image.Image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.info.clear()
    width, height = image.size
    largest = max(width, height)
    size = tuple(max(1, (side * SIZE * 2 + largest) // (largest * 2)) for side in image.size)
    resized = image.resize(size, Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (SIZE, SIZE), PADDING)
    canvas.paste(resized, ((SIZE - size[0]) // 2, (SIZE - size[1]) // 2))
    pixels = np.asarray(canvas, dtype=np.float32) / np.float32(255)
    pixels = (pixels - np.asarray(MEAN, np.float32)) / np.asarray(STD, np.float32)
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None]), resized


class Calibration(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    temperature: float = Field(gt=0)
    confidence_threshold: float = Field(ge=0, le=1)
    margin_threshold: float = Field(ge=0, le=1)


class Manifest(BaseModel):
    model_config = ConfigDict(strict=True)
    status: Literal["approved"]
    smoke: Literal[False]
    model_version: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    model_file: str = Field(pattern=r"^[A-Za-z0-9_-]+\.onnx$")
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    labels_file: Literal[LABELS_FILE]
    labels_sha256: str
    active_class_mapping: list[dict] = Field(min_length=2)
    enabled_crops: list[str] = Field(min_length=1)
    calibration: Calibration
    preprocessing: dict
    input_name: Literal["image"]
    output_name: Literal["logits"]
    download_url: str = Field(
        pattern=r"^https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/releases/download/"
        r"[A-Za-z0-9._-]+/[A-Za-z0-9_-]+\.onnx$"
    )

    @model_validator(mode="after")
    def validate_download_url(self) -> Self:
        _, tag, filename = self.download_url.rsplit("/", 2)
        if tag.lower() == "latest":
            raise ValueError("Model download URL must use a pinned release tag")
        if filename != self.model_file:
            raise ValueError("Model download URL filename must match model_file")
        return self


def read_manifest(path: Path) -> Manifest:
    manifest = Manifest.model_validate_json(path.read_bytes())
    data = LABELS.read_bytes().replace(b"\r\n", b"\n")
    if (
        sha256(data).hexdigest() != manifest.labels_sha256
        or manifest.preprocessing != preprocessing()
    ):
        raise ValueError("Model contract mismatch")
    labels = json.loads(data)["labels"]
    previous = -1
    categories: dict[str, set[str]] = {}
    for output, entry in enumerate(manifest.active_class_mapping):
        index = entry["class_index"]
        if index <= previous or entry != {**labels[index], "output_index": output}:
            raise ValueError("Invalid label order")
        previous = index
        if entry["release_eligible"]:
            categories.setdefault(entry["crop"], set()).add(entry["health_category"])
    if any(categories.get(crop) != {"healthy", "disease"} for crop in manifest.enabled_crops):
        raise ValueError("Invalid enabled crops")
    return manifest


@lru_cache(maxsize=1)
def load_session(path: Path, digest: str, revision: tuple, classes: int):
    with path.open("rb") as stream:
        data = stream.read(MAX_MODEL_BYTES + 1)
    if len(data) > MAX_MODEL_BYTES or sha256(data).hexdigest() != digest:
        raise ValueError("Model digest mismatch")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.log_severity_level = 4
    session = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
    (source,) = session.get_inputs()
    (target,) = session.get_outputs()
    for node, name, shape in ((source, "image", [3, SIZE, SIZE]), (target, "logits", [classes])):
        if (
            node.name != name
            or node.type != "tensor(float)"
            or node.shape[1:] != shape
            or isinstance(node.shape[0], int)
            and node.shape[0] != 1
        ):
            raise ValueError("Unexpected model tensors")
    # The scan worker watchdog bounds this pass as part of session creation.
    (result,) = session.run(["logits"], {"image": np.zeros((1, 3, SIZE, SIZE), dtype=np.float32)})
    if result.shape != (1, classes) or not np.isfinite(result).all():
        raise ValueError("Invalid logits")
    return session


_session_lock = Lock()


def quality_issue(image: Image.Image) -> str | None:
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    if gray.mean() < 40:
        return "dark"
    if min(gray.shape) < 3:
        return "blur"
    laplacian = (
        gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1]
    )
    return "blur" if laplacian.var() < 30 else None


class OnnxPredictor:
    def __init__(self, manifest: Path = MANIFEST):
        self.path = manifest

    def model(self):
        with _session_lock:
            meta = read_manifest(self.path)
            path = self.path.with_name(meta.model_file).resolve()
            stat = path.stat()
            revision = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            return meta, load_session(path, meta.sha256, revision, len(meta.active_class_mapping))

    def is_ready(self) -> bool:
        try:
            self.model()
            return True
        except Exception:
            return False

    def crops(self) -> list[str]:
        return sorted(read_manifest(self.path).enabled_crops)

    def predict(self, image: BinaryIO, *, crop: str | None, locale: str | None) -> Prediction:
        with image, Image.open(image) as photo:
            pixels, resized = preprocess(photo)
        del image, photo
        meta, session = self.model()
        crop = (crop or "").strip().lower() or None

        def uncertain(reason, action="retake_in_daylight", confidence=None):
            return Prediction(
                status="uncertain",
                crop=crop,
                disease=None,
                reason=reason,
                action=action,
                confidence=confidence,
                modelVersion=meta.model_version,
            )

        if crop and crop not in meta.enabled_crops:
            return uncertain("unsupported_crop", "choose_supported_crop")
        if issue := quality_issue(resized):
            return uncertain(issue)
        del resized
        (result,) = session.run(["logits"], {"image": pixels})
        if result.shape != (1, len(meta.active_class_mapping)) or not np.isfinite(result).all():
            raise ValueError("Invalid logits")
        calibration = meta.calibration
        with np.errstate(over="raise", invalid="raise"):
            logits = result[0].astype(np.float64) / calibration.temperature
            weights = np.exp(logits - logits.max())
            scores = weights / weights.sum()
        top = scores.argmax()
        confidence = float(scores[top])
        margin = confidence - np.partition(scores, -2)[-2]
        label = meta.active_class_mapping[top]
        if confidence < calibration.confidence_threshold:
            return uncertain("low_confidence", confidence=confidence)
        if margin <= 0 or margin < calibration.margin_threshold:
            return uncertain("small_gap", confidence=confidence)
        if not label["release_eligible"] or label["crop"] not in meta.enabled_crops:
            return uncertain("unsupported_crop", "choose_supported_crop")
        if crop and label["crop"] != crop:
            return uncertain("crop_mismatch", "check_crop")
        healthy = label["health_category"] == "healthy"
        return Prediction(
            status="healthy" if healthy else "possible_disease",
            crop=label["crop"],
            disease=None if healthy else label["condition"],
            reason="no_checked_signs" if healthy else "possible_match",
            action="monitor" if healthy else "consult_adviser",
            confidence=confidence,
            modelVersion=meta.model_version,
        )

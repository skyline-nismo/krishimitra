"""Data, preprocessing and scoring contracts shared by the offline pipeline."""

import hashlib
import json
import math
import stat
from collections import Counter
from io import BytesIO
from pathlib import Path, PureWindowsPath

import numpy as np
from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parents[1]
REGISTRY = REPO / "ml/datasets.json"
LABELS_FILE = "src/krishimitra/ml/labels.json"
LEGACY_CRLF = "c95b5d6270c107e2a2b3366fdd73a85db67a1040034a6647221e3468d3ca33b4"
SIZE = 224
PADDING = (128, 128, 128)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 24_000_000


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def same_json(actual, expected):
    # JSON booleans, floats and integers must stay distinct even inside nested objects.
    return json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(
        expected, sort_keys=True, allow_nan=False
    )


def hashed_json(path):
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def labels_sha256(data):
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def active_labels(labels):
    categories = {}
    for label in labels:
        categories.setdefault(label["crop"], set()).add(label["health_category"])
    return [
        {
            **label,
            "release_eligible": label["release_eligible"]
            and {"healthy", "disease"} <= categories[label["crop"]],
        }
        for label in labels
    ]


def verify_label_digests(config, data):
    data = data.replace(b"\r\n", b"\n")
    if b"\r" in data:
        raise ValueError("invalid labels line endings")
    digest = hashlib.sha256(data).hexdigest()
    legacy = config["labels_sha256"] == LEGACY_CRLF
    legacy_keys = {"legacy_labels_sha256_crlf", "labels_sha256_crlf"} & config.keys()
    if legacy or legacy_keys:
        if (
            any(config[key] != LEGACY_CRLF for key in legacy_keys)
            or hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest() != LEGACY_CRLF
        ):
            raise ValueError("legacy labels differ from canonical labels")
        config = {**config, "legacy_labels_sha256_crlf": LEGACY_CRLF}
        if legacy:
            config["labels_sha256"] = digest
    if config["labels_sha256"] != digest or config.get("labels_sha256_lf", digest) != digest:
        raise ValueError("labels digest mismatch")
    return config


def local_taxonomy(entry):
    return "crop" in entry and "healthy_folders" in entry


def validate_label_types(label, *, local=False):
    if type(label["class_index"]) is not int and not (local and label["class_index"] is None):
        raise ValueError("invalid class index type")
    if type(label.get("release_eligible")) is not bool:
        raise ValueError("invalid release eligibility type")


def canonical_config(config, labels_path=REPO / LABELS_FILE):
    data = labels_path.read_bytes()
    config = verify_label_digests(config, data)
    labels = {row["class_index"]: row for row in json.loads(data)["labels"]}
    entry = read_json(REGISTRY).get(config["dataset"], {})
    mapping = config["active_class_mapping"]
    for index, row in enumerate(mapping):
        validate_label_types(row, local=local_taxonomy(entry))
        if type(row.get("output_index")) is not int or row["output_index"] != index:
            raise ValueError("invalid active mapping output index")
        if row["class_index"] is None and "legacy_labels_sha256_crlf" not in config:
            if (
                row["dataset_source"] != config["dataset"]
                or row["crop"] != entry["crop"]
                or row["release_eligible"]
            ):
                raise ValueError("invalid local taxonomy label")
            continue
        canonical = labels.get(row["class_index"])
        if canonical is None or row != {
            **canonical,
            "output_index": index,
            "release_eligible": canonical["release_eligible"] and row["release_eligible"],
        }:
            raise ValueError("active mapping differs from canonical labels")
    return {**config, "active_class_mapping": active_labels(mapping)}


def read_splits(path, source_root=None):
    from .prepare import verify_audit

    splits, digest = hashed_json(path)
    audit = read_json(local_file(path.parent, "manifest.json"))
    if audit.get("splits_sha256") != digest:
        raise ValueError("split artifact does not match its audit manifest")
    verify_audit(splits, audit, source_root, digest)
    return splits, digest


def reject_link(path):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError("linked path")
    return info


def local_file(root, relative):
    parts = relative.split("/")
    if (
        "\\" in relative
        or ":" in relative
        or PureWindowsPath(relative).anchor
        or any(part in {"", ".", ".."} or part.endswith((".", " ")) for part in parts)
    ):
        raise ValueError("unsafe relative path")
    path = root
    for part in parts:
        path = path / part
        info = reject_link(path)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("expected a regular file")
    if info.st_nlink > 1:
        raise ValueError("hard-linked dataset file")
    return path


def local_root(path):
    path = path.absolute()
    for component in (*reversed(path.parents), path):
        reject_link(component)
    if not path.is_dir():
        raise ValueError("expected a dataset directory")
    return path


def image_bytes(path):
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("encoded image exceeds 8 MiB")
    return data


def open_image(data):
    image = Image.open(BytesIO(data), formats=["JPEG", "PNG", "WEBP"])
    if image.width * image.height > MAX_PIXELS or getattr(image, "n_frames", 1) != 1:
        image.close()
        raise ValueError("expected a single frame of at most 24 MP")
    return image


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


def preprocess(image, augment=None):
    image = ImageOps.exif_transpose(image).convert("RGB")
    if augment is not None:
        image = augment(image)
    width, height = image.size
    largest = max(width, height)
    size = tuple(max(1, (side * SIZE * 2 + largest) // (largest * 2)) for side in image.size)
    resized = image.resize(size, Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (SIZE, SIZE), PADDING)
    canvas.paste(resized, ((SIZE - size[0]) // 2, (SIZE - size[1]) // 2))
    pixels = np.asarray(canvas, dtype=np.float32) / np.float32(255)
    pixels = (pixels - np.asarray(MEAN, np.float32)) / np.asarray(STD, np.float32)
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])


def class_counts(rows):
    return dict(sorted(Counter(row["source_label"] for row in rows).items()))


def probabilities(logits, temperature):
    scaled = np.asarray(logits, dtype=np.float64) / temperature
    weights = np.exp(scaled - scaled.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def top_scores(probs):
    top = probs.argmax(axis=1)
    confidence = probs[np.arange(len(top)), top]
    runner_up = np.partition(probs, -2, axis=1)[:, -2] if probs.shape[1] > 1 else 0
    return top, confidence, confidence - runner_up


def classify(logits, calibration):
    top, confidence, margin = top_scores(probabilities(logits, calibration["temperature"]))
    answered = (confidence >= calibration["confidence_threshold"]) & (
        margin >= calibration["margin_threshold"]
    )
    return np.where(answered, top, -1), np.where(answered, "identified", "uncertain")


def validate_calibration(calibration, checkpoint_sha):
    if calibration["checkpoint_sha256"] != checkpoint_sha:
        raise ValueError("calibration belongs to a different checkpoint")
    temperature = calibration["temperature"]
    if (
        not math.isfinite(temperature)
        or temperature <= 0
        or any(
            not 0 <= calibration[key] <= 1 for key in ("confidence_threshold", "margin_threshold")
        )
    ):
        raise ValueError("invalid calibration parameters")
    return calibration


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def wilson95(successes, total):
    if not total:
        return None
    z = 1.959963984540054
    proportion = successes / total
    scale = 1 + z**2 / total
    center = (proportion + z**2 / (2 * total)) / scale
    radius = z * math.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2)) / scale
    return [max(0.0, center - radius), min(1.0, center + radius)]


def confusion_matrix(targets, predictions, classes):
    matrix = np.zeros((classes, classes + 1), dtype=int)
    np.add.at(matrix, (targets, predictions), 1)
    return matrix


def macro_f1(matrix):
    correct = matrix[:, :-1].diagonal()
    counts = matrix.sum(axis=1) + matrix[:, :-1].sum(axis=0)
    return float(
        np.divide(2 * correct, counts, out=np.zeros_like(correct, float), where=counts > 0).mean()
    )


def metrics(targets, predictions, labels):
    return matrix_metrics(confusion_matrix(targets, predictions, len(labels)), labels)


def matrix_metrics(matrix, labels):
    correct = matrix[:, :-1].diagonal()
    support = matrix.sum(axis=1)
    predicted = matrix[:, :-1].sum(axis=0)
    answered = int(predicted.sum())
    healthy = [index for index, label in enumerate(labels) if label["health_category"] == "healthy"]
    diseased = [
        index for index, label in enumerate(labels) if label["health_category"] == "disease"
    ]
    false_healthy = int(matrix[np.ix_(diseased, healthy)].sum())
    diseased_count = int(support[diseased].sum())
    per_crop = {}
    for crop in sorted({label["crop"] for label in labels}):
        indices = [index for index, label in enumerate(labels) if label["crop"] == crop]
        hits = int(correct[indices].sum())
        actual = int(support[indices].sum())
        called = int(predicted[indices].sum())
        per_crop[crop] = {
            "labelled": actual,
            "predicted": called,
            "precision": ratio(hits, called),
            "recall": ratio(hits, actual),
        }
    return {
        "class_counts": support.tolist(),
        "per_crop": per_crop,
        "macro_f1": macro_f1(matrix),
        "confusion_matrix": matrix.tolist(),
        "confusion_columns": [*range(len(labels)), "uncertain"],
        "answered": answered,
        "coverage": ratio(answered, int(support.sum())),
        "error_among_answered": ratio(answered - int(correct.sum()), answered),
        "false_healthy": {
            "count": false_healthy,
            "labelled_diseased": diseased_count,
            "rate": ratio(false_healthy, diseased_count),
            "wilson_95_ci": wilson95(false_healthy, diseased_count),
        },
    }

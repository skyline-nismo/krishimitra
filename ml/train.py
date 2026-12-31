"""Train a local CNN or MobileNetV3 Small using train and validation partitions."""

import argparse
import copy
import hashlib
import json
import math
import os
import re
import sys
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple
from uuid import uuid4

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "ml"

from .common import (  # noqa: E402
    LABELS_FILE,
    PADDING,
    REPO,
    SIZE,
    active_labels,
    canonical_config,
    confusion_matrix,
    image_bytes,
    local_file,
    local_root,
    macro_f1,
    open_image,
    preprocess,
    preprocessing,
    read_splits,
    same_json,
    sha256,
    verify_label_digests,
)
from .prepare import verify_extra  # noqa: E402

MODELS = ("cnn", "mobilenet_v3_small")
AUGMENT = transforms.Compose(
    [
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(
            10, interpolation=transforms.InterpolationMode.BILINEAR, fill=PADDING
        ),
        transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.10),
    ]
)
FIELD_AUGMENT = transforms.Compose(
    [
        transforms.RandomApply(
            [
                transforms.RandomResizedCrop(
                    SIZE,
                    scale=(0.55, 1.0),
                    ratio=(0.75, 1.33),
                    interpolation=transforms.InterpolationMode.BILINEAR,
                )
            ],
            p=0.8,
        ),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(
            25, interpolation=transforms.InterpolationMode.BILINEAR, fill=PADDING
        ),
        transforms.RandomPerspective(
            distortion_scale=0.15,
            p=0.25,
            interpolation=transforms.InterpolationMode.BILINEAR,
            fill=PADDING,
        ),
        transforms.ColorJitter(brightness=0.30, contrast=0.30, saturation=0.30, hue=0.04),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.2),
        transforms.RandomAutocontrast(p=0.15),
    ]
)
FIELD_ERASE = transforms.RandomErasing(p=0.2, scale=(0.02, 0.10), ratio=(0.3, 3.3), value=0.0)


class SmallCNN(nn.Sequential):
    def __init__(self, classes):
        super().__init__(
            nn.Conv2d(3, 16, 5, stride=4, padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(64, classes),
        )


def build_model(name, classes, pretrained=False):
    if name == "cnn":
        return SmallCNN(classes)
    if name != "mobilenet_v3_small":
        raise ValueError(f"unsupported model: {name}")
    model = mobilenet_v3_small(weights=None)
    if pretrained:
        filename = MobileNet_V3_Small_Weights.DEFAULT.url.rsplit("/", 1)[-1]
        cached = Path(torch.hub.get_dir()) / "checkpoints" / filename
        if not cached.is_file():
            raise ValueError(
                f"pretrained weights missing at {cached}; "
                "use --no-pretrained or supply the cached file"
            )
        model.load_state_dict(torch.load(cached, map_location="cpu", weights_only=True))
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, classes)
    return model


class Images(Dataset):
    def __init__(self, root, rows, indices, augment=None, tensor_augment=None):
        self.root = root
        self.rows = rows
        self.indices = indices
        self.augment = augment
        self.tensor_augment = tensor_augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = local_file(self.root, row["path"])
        data = image_bytes(path)
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"image changed since preparation: {row['path']}")
        with open_image(data) as image:
            tensor = torch.from_numpy(preprocess(image, self.augment)[0])
        if self.tensor_augment is not None:
            tensor = self.tensor_augment(tensor)
        return tensor, self.indices[row["label"]]


def extra_indices_for(extra_splits, primary_labels):
    canonical = {
        label["class_index"]: label["output_index"]
        for label in primary_labels
        if label["class_index"] is not None
    }
    indices = {}
    for name, label in extra_splits["labels"].items():
        index = label["class_index"]
        if index is None or index not in canonical:
            raise ValueError(f"extra dataset label absent from primary mapping: {name}")
        indices[name] = canonical[index]
    return indices


def present_macro_f1(targets, predictions, num_classes):
    matrix = confusion_matrix(targets, predictions, num_classes)
    square = matrix[:, :num_classes]
    support = matrix.sum(axis=1)
    present = support > 0
    if not present.any():
        return 0.0
    denom = support + square.sum(axis=0)
    per_class = np.divide(
        2 * np.diag(square), denom, out=np.zeros(num_classes, float), where=denom > 0
    )
    return float(per_class[present].mean())


def rosters(splits):
    train = splits["train"]
    val = splits["val"]
    if not train or not val or not splits["test"]:
        raise ValueError("training requires non-empty train, validation and test partitions")
    names = {row["label"] for row in train}
    for part in ("val", "test"):
        if any(row["label"] not in names for row in splits[part]):
            raise ValueError(f"{part} contains labels absent from training")
    labels = sorted(
        (splits["labels"][name] for name in names),
        key=lambda label: (
            label["class_index"] is None,
            label["class_index"] or 0,
            label["source_label"],
        ),
    )
    if len(labels) < 2:
        raise ValueError("training requires at least two classes")
    return active_labels([{**label, "output_index": index} for index, label in enumerate(labels)])


def smoke_subset(rows, labels, seed):
    generator = np.random.default_rng(seed)
    classes = {label["source_label"]: [] for label in labels}
    for row in rows:
        classes[row["label"]].append(row)
    selected = []
    for group in classes.values():
        for index in generator.permutation(len(group))[:2]:
            selected.append(group[index])
    return selected


def data_fingerprint(splits):
    data = {key: splits[key] for key in ("dataset", "train", "val", "labels", "labels_sha256")}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


EXTRA_KEYS = ("extra_dataset", "extra_train_val_sha256", "extra_splits_sha256")
INVENTORY_KEYS = ("train_val_sha256", *EXTRA_KEYS, "init_from_checkpoint_sha256")
MIXED_SETTINGS = {
    "extra_fraction",
    "extra_val_weight",
    "requested_epoch_samples",
    "effective_epoch_samples",
}


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def verify_ancestry(config, checkpoint_sha=None):
    modern = {*EXTRA_KEYS, "init_from_checkpoint_sha256", "inherited_inventories"}
    modern_fields = modern | {
        "requested_epochs",
        "requested_device",
        "requested_amp",
        "augment_profile",
        "no_pretrained",
        "cosine_lr",
        "label_smoothing",
        "weight_decay",
    }
    if modern_fields & config.keys() and not modern <= config.keys():
        raise ValueError("incomplete inventory configuration")
    mixed = config.get("extra_dataset") is not None
    if mixed:
        if not MIXED_SETTINGS <= config.keys():
            raise ValueError("incomplete mixed inventory configuration")
    elif MIXED_SETTINGS & config.keys() or any(
        key.startswith("extra_") and key not in EXTRA_KEYS for key in config
    ):
        raise ValueError("mixed settings without extra inventory")
    chain = config.get("inherited_inventories", [])
    if not isinstance(chain, list):
        raise ValueError("invalid inherited inventory chain")
    seen = {checkpoint_sha}
    parent = None
    previous_extra = None
    for record in chain:
        if (
            not isinstance(record, dict)
            or record.keys() != {*INVENTORY_KEYS, "checkpoint_sha256"}
            or not valid_sha(record["checkpoint_sha256"])
            or record["checkpoint_sha256"] in seen
            or record["init_from_checkpoint_sha256"] != parent
            or record["train_val_sha256"] != config.get("train_val_sha256")
        ):
            raise ValueError("invalid inherited primary inventory or checkpoint chain")
        parent = record["checkpoint_sha256"]
        seen.add(parent)
    if config.get("init_from_checkpoint_sha256") != parent:
        raise ValueError("incomplete inherited inventory chain")
    for record in (*chain, config):
        extra = tuple(record.get(k) for k in EXTRA_KEYS)
        if previous_extra is not None and extra != previous_extra:
            raise ValueError("inherited extra inventory differs from audited configuration")
        if any(value is not None for value in extra):
            if not isinstance(extra[0], str) or not extra[0] or not all(map(valid_sha, extra[1:])):
                raise ValueError("incomplete extra inventory")
            previous_extra = extra


@contextmanager
def checked_open(path, mode="rb"):
    root = local_root(path.parent)
    try:
        before = local_file(root, path.name).stat()
    except FileNotFoundError:
        if mode == "rb":
            raise
        before = None

    def opener(name, flags):
        return os.open(name, flags | getattr(os, "O_NOFOLLOW", 0))

    with open(path, mode, opener=opener) as stream:
        opened = os.fstat(stream.fileno())
        if (before and not os.path.samestat(before, opened)) or not os.path.samestat(
            opened, local_file(root, path.name).stat()
        ):
            raise ValueError("file changed while opening")
        yield stream


class Snapshot(NamedTuple):
    raw: bytes
    digest: str
    identity: tuple[int, int]


def snapshot(path):
    with checked_open(path) as stream:
        info = os.fstat(stream.fileno())
        raw = stream.read()
    return Snapshot(raw, hashlib.sha256(raw).hexdigest(), (info.st_dev, info.st_ino))


def decode_checkpoint(raw, labels_path=REPO / LABELS_FILE):
    state = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    state["config"] = canonical_config(state["config"], labels_path)
    if state["config"]["preprocessing"] != preprocessing():
        raise ValueError("checkpoint preprocessing differs from the current contract")
    return state


def checkpoint_snapshot(path, labels_path=REPO / LABELS_FILE):
    file = snapshot(path)
    return decode_checkpoint(file.raw, labels_path), file.digest


def load_checkpoint(path, labels_path=REPO / LABELS_FILE):
    return checkpoint_snapshot(path, labels_path)[0]


def checkpoint_model(state):
    config = state["config"]
    model = build_model(config["model"], len(config["active_class_mapping"]))
    model.load_state_dict(state["model_state"])
    return model.eval()


@torch.inference_mode()
def collect_logits(model, loader, device):
    logits, targets = [], []
    for image, label in loader:
        logits.append(model(image.to(device)).cpu().numpy())
        targets.append(label.numpy())
    return np.concatenate(logits), np.concatenate(targets)


ARTIFACTS = ("best.pt", "history.json", "run_config.json", "last.pt")
PENDING = ".pending"
LOCK = ".run.lock"


@contextmanager
def run_lock(root):
    # Keep the lock inode in place. Closing the handle releases the OS lock.
    with checked_open(root / LOCK, "a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt

                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError("training output is locked") from error
        yield


def sync_directory(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def optional_snapshot(path):
    try:
        return snapshot(path)
    except FileNotFoundError:
        return None


def artifacts(root):
    return {name: optional_snapshot(root / name) for name in ARTIFACTS}


def digests(files):
    return {name: file.digest if file else None for name, file in files.items()}


def artifact_hashes(root):
    return digests(artifacts(root))


def json_bytes(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def stage_file(directory, name, value):
    path = directory / name
    with path.open("xb") as stream:
        if name.endswith(".pt"):
            torch.save(value, stream)
        else:
            stream.write(json_bytes(value))
        stream.flush()
        os.fsync(stream.fileno())
    return sha256(local_file(directory, name))


def check_generation(files):
    if None in files.values():
        raise ValueError("missing best.pt or other training artifact")
    state = decode_checkpoint(files["last.pt"].raw)
    best_sha = files["best.pt"].digest
    if state.get("best_sha256") != best_sha:
        raise ValueError("best.pt differs from checkpoint")
    expected = {**state["config"], "best_sha256": best_sha}
    history = state["history"]
    if (
        not same_json(json.loads(files["run_config.json"].raw), expected)
        or not same_json(json.loads(files["history.json"].raw), history)
        or not isinstance(state.get("run_id"), str)
        or not re.fullmatch("[0-9a-f]{32}", state["run_id"])
        or type(state["epoch"]) is not int
        or not 1 <= state["epoch"] == len(history) <= state["config"]["epochs"]
        or any(
            type(row["epoch"]) is not int or row["epoch"] != i for i, row in enumerate(history, 1)
        )
    ):
        raise ValueError("output directory differs from checkpoint")
    best = decode_checkpoint(files["best.pt"].raw)
    if (
        best.get("run_id") != state["run_id"]
        or not same_json(best["config"], state["config"])
        or type(best["epoch"]) is not int
        or not 1 <= best["epoch"] <= state["epoch"]
        or best["epoch"] != state["best"]["epoch"]
        or not same_json(best["history"], history[: best["epoch"]])
    ):
        raise ValueError("best.pt belongs to a different generation")
    state["best"] = best
    return state


def generation_info(state, hashes):
    return {
        "run_id": state["run_id"],
        "epoch": state["epoch"],
        "last_sha256": hashes["last.pt"],
        "best_sha256": hashes["best.pt"],
        "config_sha256": hashlib.sha256(json_bytes(state["config"])).hexdigest(),
        "history_sha256": hashlib.sha256(json_bytes(state["history"])).hexdigest(),
    }


def check_successor(state, marker, current):
    previous = marker["previous"]
    predecessor = marker["predecessor"]
    prior = {**state, "epoch": state["epoch"] - 1, "history": state["history"][:-1]}
    if (
        not same_json(predecessor, generation_info(prior, previous))
        or not same_json(state.get("predecessor"), predecessor)
        or (state["best"]["epoch"] == state["epoch"])
        != (state["best_sha256"] != previous["best.pt"])
    ):
        raise ValueError("invalid successor generation")
    if prior["epoch"] == 0:
        if any(value is not None for value in previous.values()):
            raise ValueError("unexpected predecessor for first epoch")
        return
    # last.pt is installed last. Until then it anchors the pending history and run.
    if previous["last.pt"] is None:
        raise ValueError("missing predecessor checkpoint")
    if current["last.pt"].digest == previous["last.pt"]:
        old = decode_checkpoint(current["last.pt"].raw)
        if (
            not same_json(generation_info(old, previous), predecessor)
            or old["best_sha256"] != previous["best.pt"]
            or not same_json(old["history"], prior["history"])
            or not same_json(old["config"], state["config"])
        ):
            raise ValueError("invalid successor for existing checkpoint")
    elif digests(current) != marker["updated"]:
        raise ValueError("last.pt published before the other artifacts")
    old_config = {**state["config"], "best_sha256": previous["best.pt"]}
    if (
        previous["history.json"] != predecessor["history_sha256"]
        or previous["run_config.json"] != hashlib.sha256(json_bytes(old_config)).hexdigest()
    ):
        raise ValueError("invalid predecessor configuration or history")


def replace_artifact(root, name, source, destination):
    pending = local_root(root / PENDING)
    if snapshot(pending / name) != source or optional_snapshot(root / name) != destination:
        raise ValueError("training artifact changed before replacement")
    if os.name == "posix":
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        fd = os.open(root, flags)
        try:
            stage_fd = os.open(PENDING, flags, dir_fd=fd)
            try:
                os.replace(name, name, src_dir_fd=stage_fd, dst_dir_fd=fd)
            finally:
                os.close(stage_fd)
        finally:
            os.close(fd)
    else:
        (pending / name).replace(root / name)


def finish_generation(root, *, recovering=False):
    # Caller holds the run lock until the marker is retired or quarantined.
    pending = local_root(root / PENDING)
    commit = snapshot(pending / "commit.json")
    marker = json.loads(commit.raw)
    if not isinstance(marker, dict) or marker.keys() != {"previous", "updated", "predecessor"}:
        raise ValueError("invalid generation marker")
    previous, updated = marker["previous"], marker["updated"]
    current, staged = artifacts(root), artifacts(pending)
    hashes = digests(current)
    if (
        not isinstance(previous, dict)
        or not isinstance(updated, dict)
        or previous.keys() != current.keys()
        or updated.keys() != current.keys()
        or not all(map(valid_sha, updated.values()))
        or (
            any(v is not None for v in previous.values())
            and not all(map(valid_sha, previous.values()))
        )
        or any(p.name not in (*ARTIFACTS, "commit.json") for p in pending.iterdir())
    ):
        raise ValueError("invalid generation marker")
    if any(hashes[k] not in (previous[k], updated[k]) for k in ARTIFACTS):
        raise ValueError("unrecoverable generation or unrelated target")
    proposed = {k: staged[k] or current[k] for k in ARTIFACTS}
    if digests(proposed) != updated:
        if not recovering or hashes != previous or None in hashes.values():
            raise ValueError("unrecoverable generation")
        state = check_generation(current)
        if not same_json(generation_info(state, previous), marker["predecessor"]):
            raise ValueError("invalid fallback predecessor")
        if (
            artifacts(root) != current
            or artifacts(pending) != staged
            or snapshot(pending / "commit.json") != commit
        ):
            raise ValueError("generation changed during fallback")
        pending.rename(root / (".quarantine-" + uuid4().hex))
        sync_directory(root)
        return state, previous

    state = check_generation(proposed)
    check_successor(state, marker, current)
    for name in ARTIFACTS:
        if staged[name] is not None:
            replace_artifact(root, name, staged[name], current[name])
    sync_directory(root)
    if (
        artifact_hashes(root) != updated
        or snapshot(pending / "commit.json") != commit
        or set(pending.iterdir()) != {pending / "commit.json"}
    ):
        raise ValueError("published generation differs from commit")
    with TemporaryDirectory(dir=root) as directory:
        pending.rename(Path(directory) / "completed")
        sync_directory(root)
    return state, updated


def publish_generation(root, state, best, previous):
    root = local_root(root)
    with run_lock(root):
        pending = root / PENDING
        files = artifacts(root)
        if pending.exists() or pending.is_symlink() or digests(files) != previous:
            raise ValueError("training output changed during the run")
        prior = (
            check_generation(files)
            if previous["last.pt"]
            else {"run_id": state["run_id"], "epoch": 0, "history": [], "config": state["config"]}
        )
        predecessor = generation_info(prior, previous)
        del files, prior
        with TemporaryDirectory(dir=root) as directory:
            stage = local_root(Path(directory))
            updated = previous.copy()
            if best["epoch"] == state["epoch"]:
                updated["best.pt"] = stage_file(stage, "best.pt", best)
            best_sha = updated["best.pt"]
            updated["history.json"] = stage_file(stage, "history.json", state["history"])
            updated["run_config.json"] = stage_file(
                stage, "run_config.json", {**state["config"], "best_sha256": best_sha}
            )
            updated["last.pt"] = stage_file(
                stage,
                "last.pt",
                {**state, "best": best, "best_sha256": best_sha, "predecessor": predecessor},
            )
            stage_file(
                stage,
                "commit.json",
                {"previous": previous, "updated": updated, "predecessor": predecessor},
            )
            sync_directory(stage)
            stage.rename(pending)
            sync_directory(root)
        return finish_generation(root)[1]


def resume_state(args):
    if args.resume.absolute() != args.out_dir.absolute() / "last.pt":
        raise ValueError("resume requires the output directory's last.pt")
    root = local_root(args.out_dir)
    if not (root / "last.pt").is_file() and not (root / PENDING / "commit.json").is_file():
        raise ValueError("resume requires last.pt or a pending transaction")
    with run_lock(root):
        if (root / PENDING).exists() or (root / PENDING).is_symlink():
            return finish_generation(root, recovering=True)
        files = artifacts(root)
        return check_generation(files), digests(files)


def train(args):
    init_from = getattr(args, "init_from", None)
    extra_splits_path = getattr(args, "extra_splits", None)
    extra_root_path = getattr(args, "extra_root", None)
    extra_fraction = getattr(args, "extra_fraction", 0.35)
    extra_val_weight = getattr(args, "extra_val_weight", 0.5)
    epoch_samples = getattr(args, "epoch_samples", None)
    augment_profile = getattr(args, "augment_profile", "default")
    label_smoothing = getattr(args, "label_smoothing", 0.0)
    weight_decay = getattr(args, "weight_decay", 0.01)
    cosine_lr = getattr(args, "cosine_lr", False)

    if init_from and args.resume:
        raise ValueError("--init-from and --resume are mutually exclusive")
    if (extra_splits_path is None) != (extra_root_path is None):
        raise ValueError("--extra-splits and --extra-root must be provided together")
    if epoch_samples is not None and (extra_splits_path is None or epoch_samples < 1):
        raise ValueError("--epoch-samples requires extra data and a positive count")

    splits, _ = read_splits(args.splits, args.root)
    if not splits["source"]["enabled"] or splits["source"].get("role") == "external_test":
        raise ValueError("training requires an enabled dataset with a training role")
    labels = rosters(splits)
    root = local_root(args.root)
    train_rows, val_rows = splits["train"], splits["val"]
    if args.smoke:
        train_rows = smoke_subset(train_rows, labels, args.seed)
        val_rows = smoke_subset(val_rows, labels, args.seed)
        torch.set_num_threads(min(2, torch.get_num_threads()))

    extra_splits = extra_sha = None
    extra_root = None
    extra_train_rows = []
    extra_val_rows = []
    extra_indices = None
    if extra_splits_path is not None:
        extra_splits, extra_sha = read_splits(extra_splits_path, extra_root_path)
        verify_extra(extra_splits, splits)
        label_bytes = (REPO / LABELS_FILE).read_bytes()
        primary_labels_sha = verify_label_digests(splits, label_bytes)["labels_sha256"]
        extra_labels_sha = verify_label_digests(extra_splits, label_bytes)["labels_sha256"]
        if extra_labels_sha != primary_labels_sha:
            raise ValueError("extra dataset labels digest differs from primary dataset")
        extra_indices = extra_indices_for(extra_splits, labels)
        extra_root = local_root(extra_root_path)
        extra_train_rows, extra_val_rows = extra_splits["train"], extra_splits["val"]
        if not extra_train_rows or not extra_val_rows:
            raise ValueError("extra dataset requires non-empty train and val partitions")
        if args.smoke:
            extra_train_rows = smoke_subset(
                extra_train_rows,
                [extra_splits["labels"][n] for n in sorted({r["label"] for r in extra_train_rows})],
                args.seed,
            )
            extra_val_rows = smoke_subset(
                extra_val_rows,
                [extra_splits["labels"][n] for n in sorted({r["label"] for r in extra_val_rows})],
                args.seed,
            )

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    amp = args.amp and device == "cuda"
    epochs = min(2, args.epochs) if args.smoke else args.epochs
    state, previous = resume_state(args) if args.resume else (None, dict.fromkeys(ARTIFACTS))
    run_id = state["run_id"] if state else uuid4().hex
    init_sha = state["config"].get("init_from_checkpoint_sha256") if state else None
    pretrained = args.model == "mobilenet_v3_small" and not (
        args.no_pretrained or args.smoke or init_from is not None or init_sha
    )
    config = {
        "model": args.model,
        "epochs": epochs,
        "requested_epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "patience": args.patience,
        "freeze_backbone_epochs": args.freeze_backbone_epochs,
        "device": device,
        "amp": amp,
        "requested_device": args.device,
        "requested_amp": args.amp,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "pretrained": pretrained,
        "no_pretrained": args.no_pretrained,
        "smoke": args.smoke,
        "dataset": splits["dataset"],
        "train_val_sha256": data_fingerprint(splits),
        "labels_file": splits.get("labels_file", LABELS_FILE),
        "labels_sha256": splits["labels_sha256"],
        "active_class_mapping": labels,
        "preprocessing": preprocessing(),
        "augment_profile": augment_profile,
        "label_smoothing": label_smoothing,
        "weight_decay": weight_decay,
        "cosine_lr": cosine_lr,
        "init_from_checkpoint_sha256": init_sha,
        "inherited_inventories": state["config"]["inherited_inventories"] if state else [],
        "extra_dataset": extra_splits["dataset"] if extra_splits else None,
        "extra_train_val_sha256": data_fingerprint(extra_splits) if extra_splits else None,
        "extra_splits_sha256": extra_sha,
    }
    init_state = None
    if init_from is not None:
        init_state, init_sha = checkpoint_snapshot(init_from)
        if init_state["config"]["model"] != args.model:
            raise ValueError("--init-from model differs from --model")
        if json.dumps(init_state["config"]["active_class_mapping"], sort_keys=True) != json.dumps(
            labels, sort_keys=True
        ):
            raise ValueError("--init-from active class mapping differs from training roster")
        parent = init_state["config"]
        verify_ancestry(parent, init_sha)
        config["init_from_checkpoint_sha256"] = init_sha
        config["inherited_inventories"] = [
            *parent.get("inherited_inventories", []),
            {
                "checkpoint_sha256": config["init_from_checkpoint_sha256"],
                **{key: parent.get(key) for key in INVENTORY_KEYS},
            },
        ]

    config = canonical_config(config)
    indices = {label["source_label"]: label["output_index"] for label in labels}
    batch_size = min(args.batch_size, 4) if args.smoke else args.batch_size
    if augment_profile == "field":
        train_aug, train_tensor_aug = FIELD_AUGMENT, FIELD_ERASE
    elif augment_profile == "default":
        train_aug, train_tensor_aug = AUGMENT, None
    else:
        raise ValueError(f"unsupported augment profile: {augment_profile}")

    primary_train_ds = Images(root, train_rows, indices, train_aug, train_tensor_aug)
    sampler_gen = None
    if extra_splits is not None:
        extra_train_ds = Images(
            extra_root, extra_train_rows, extra_indices, train_aug, train_tensor_aug
        )
        train_ds = ConcatDataset([primary_train_ds, extra_train_ds])
        weights = [(1.0 - extra_fraction) / len(train_rows)] * len(train_rows) + [
            extra_fraction / len(extra_train_rows)
        ] * len(extra_train_rows)
        if batch_size < 2:
            raise ValueError("mixed training requires batch size >= 2")
        num_samples = epoch_samples or len(train_ds)
        if args.smoke and epoch_samples is not None:
            num_samples = min(num_samples, 8)
        # Draw one additional sample instead of dropping a singleton batch.
        if num_samples % batch_size == 1:
            num_samples += 1
        config.update(
            extra_fraction=extra_fraction,
            extra_val_weight=extra_val_weight,
            requested_epoch_samples=epoch_samples,
            effective_epoch_samples=num_samples,
        )
        sampler_gen = torch.Generator()
        sampler_gen.manual_seed(args.seed)
        sampler = WeightedRandomSampler(
            weights, num_samples=num_samples, replacement=True, generator=sampler_gen
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=args.num_workers,
        )
        extra_val_loader = DataLoader(
            Images(extra_root, extra_val_rows, extra_indices),
            batch_size=batch_size,
            num_workers=args.num_workers,
        )
    else:
        drop_last = len(train_rows) > batch_size and len(train_rows) % batch_size == 1
        train_loader = DataLoader(
            primary_train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            drop_last=drop_last,
        )
        extra_val_loader = None

    verify_ancestry(config)
    val_loader = DataLoader(
        Images(root, val_rows, indices), batch_size=batch_size, num_workers=args.num_workers
    )

    torch.manual_seed(args.seed)
    model = build_model(args.model, len(labels), pretrained and args.resume is None).to(device)
    if init_state is not None:
        model.load_state_dict(init_state["model_state"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=args.lr * 0.05)
        if cosine_lr
        else None
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history = []
    best = None
    start = 1
    if state is not None:
        if not same_json(config, state["config"]):
            raise ValueError("resume configuration or prepared data differs from checkpoint")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        saved = state.get("scheduler_state")
        if scheduler is not None:
            if (
                not isinstance(saved, dict)
                or saved.keys() != scheduler.state_dict().keys()
                or saved["T_max"] != epochs
                or saved["last_epoch"] != state["epoch"]
                or saved["eta_min"] != scheduler.eta_min
                or saved["base_lrs"] != scheduler.base_lrs
                or saved["_last_lr"] != [group["lr"] for group in optimizer.param_groups]
            ):
                raise ValueError("invalid cosine scheduler state")
            scheduler.load_state_dict(saved)
        elif saved is not None:
            raise ValueError("unexpected scheduler state")
        if amp and state["scaler_state"]:
            scaler.load_state_dict(state["scaler_state"])
        best = state.get("best", state)
        history = state["history"]
        start = state["epoch"] + 1
        if start > epochs:
            raise ValueError("--epochs must exceed the checkpoint epoch")
        if start - 1 - best["epoch"] >= args.patience:
            raise ValueError("checkpoint already reached early stopping for this patience")
    elif args.out_dir.exists() and any(p.name != LOCK for p in args.out_dir.iterdir()):
        raise ValueError("training output directory must be empty for a new run")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    local_root(args.out_dir)
    for epoch in range(start, epochs + 1):
        torch.manual_seed(args.seed + epoch)
        if sampler_gen is not None:
            sampler_gen.manual_seed(args.seed + epoch)
        model.train()
        if args.model == "mobilenet_v3_small":
            frozen = epoch <= args.freeze_backbone_epochs
            model.features.requires_grad_(not frozen)
            model.features.train(not frozen)
        loss_sum = 0.0
        seen = 0
        for image, label in train_loader:
            optimizer.zero_grad(set_to_none=True)
            target = label.to(device)
            with torch.autocast(device_type=device, enabled=amp):
                loss = nn.functional.cross_entropy(
                    model(image.to(device)), target, label_smoothing=label_smoothing
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            batch_n = int(target.shape[0])
            loss_sum += float(loss.detach().cpu()) * batch_n
            seen += batch_n
        current_lr = float(optimizer.param_groups[0]["lr"])
        if scheduler is not None:
            scheduler.step()
        model.eval()
        logits, targets = collect_logits(model, val_loader, device)
        pv_score = macro_f1(confusion_matrix(targets, logits.argmax(axis=1), len(labels)))
        train_loss = loss_sum / seen if seen else 0.0
        if extra_val_loader is not None:
            ex_logits, ex_targets = collect_logits(model, extra_val_loader, device)
            ex_score = present_macro_f1(ex_targets, ex_logits.argmax(axis=1), len(labels))
            score = (1.0 - extra_val_weight) * pv_score + extra_val_weight * ex_score
            entry = {
                "epoch": epoch,
                "train_loss": train_loss,
                "lr": current_lr,
                "pv_val_macro_f1": pv_score,
                "extra_val_macro_f1": ex_score,
                "val_macro_f1": score,
            }
            print(
                f"epoch={epoch} loss={train_loss:.4f} lr={current_lr:.2e} "
                f"pv_val_macro_f1={pv_score:.6f} extra_val_macro_f1={ex_score:.6f} "
                f"val_macro_f1={score:.6f}"
            )
        else:
            score = pv_score
            entry = {"epoch": epoch, "val_macro_f1": score}
            print(f"epoch={epoch} loss={train_loss:.4f} val_macro_f1={score:.6f}")
        history.append(entry)
        state = {
            "run_id": run_id,
            "epoch": epoch,
            "config": config,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state": scaler.state_dict(),
            "history": history.copy(),
            "val_macro_f1": score,
        }
        if best is None or score > best["val_macro_f1"]:
            best = copy.deepcopy(state)
        previous = publish_generation(args.out_dir, state, best, previous)
        if epoch - best["epoch"] >= args.patience:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--init-from", type=Path)
    parser.add_argument("--extra-splits", type=Path)
    parser.add_argument("--extra-root", type=Path)
    parser.add_argument("--extra-fraction", type=float, default=0.35)
    parser.add_argument("--extra-val-weight", type=float, default=0.5)
    parser.add_argument("--epoch-samples", type=int)
    parser.add_argument("--augment-profile", choices=("default", "field"), default="default")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--cosine-lr", action="store_true")
    args = parser.parse_args()
    if (
        min(args.epochs, args.batch_size, args.patience) < 1
        or not (math.isfinite(args.lr) and args.lr > 0)
        or min(args.freeze_backbone_epochs, args.num_workers, args.seed) < 0
        or not (0.0 < args.extra_fraction < 1.0)
        or not (0.0 <= args.extra_val_weight <= 1.0)
        or (args.epoch_samples is not None and (args.epoch_samples < 1 or not args.extra_splits))
        or not (0.0 <= args.label_smoothing < 1.0)
        or not (math.isfinite(args.weight_decay) and args.weight_decay >= 0.0)
        or (args.extra_splits is None) != (args.extra_root is None)
        or (args.init_from is not None and args.resume is not None)
    ):
        parser.error("invalid training hyperparameters")
    train(args)


if __name__ == "__main__":
    main()

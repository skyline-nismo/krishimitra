"""Train a local CNN or MobileNetV3 Small using train and validation partitions."""

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "ml"

from .common import (  # noqa: E402
    LABELS_FILE,
    PADDING,
    REPO,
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
    write_json,
)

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
    def __init__(self, root, rows, indices, augment=None):
        self.root = root
        self.rows = rows
        self.indices = indices
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = local_file(self.root, row["path"])
        data = image_bytes(path)
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"image changed since preparation: {row['path']}")
        with open_image(data) as image:
            return torch.from_numpy(preprocess(image, self.augment)[0]), self.indices[row["label"]]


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


def load_checkpoint(path, labels_path=REPO / LABELS_FILE):
    state = torch.load(path, map_location="cpu", weights_only=True)
    state["config"] = canonical_config(state["config"], labels_path)
    if state["config"]["preprocessing"] != preprocessing():
        raise ValueError("checkpoint preprocessing differs from the current contract")
    return state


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


def save_checkpoint(path, state):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train(args):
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

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    amp = args.amp and device == "cuda"
    epochs = min(2, args.epochs) if args.smoke else args.epochs
    pretrained = args.model == "mobilenet_v3_small" and not (args.no_pretrained or args.smoke)
    config = {
        "model": args.model,
        "epochs": epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "patience": args.patience,
        "freeze_backbone_epochs": args.freeze_backbone_epochs,
        "device": device,
        "amp": amp,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "pretrained": pretrained,
        "smoke": args.smoke,
        "dataset": splits["dataset"],
        "train_val_sha256": data_fingerprint(splits),
        "labels_file": splits.get("labels_file", LABELS_FILE),
        "labels_sha256": splits["labels_sha256"],
        "active_class_mapping": labels,
        "preprocessing": preprocessing(),
    }
    config = canonical_config(config)
    indices = {label["source_label"]: label["output_index"] for label in labels}
    batch_size = min(args.batch_size, 4) if args.smoke else args.batch_size
    train_loader = DataLoader(
        Images(root, train_rows, indices, AUGMENT),
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        Images(root, val_rows, indices), batch_size=batch_size, num_workers=args.num_workers
    )

    torch.manual_seed(args.seed)
    model = build_model(args.model, len(labels), pretrained and args.resume is None).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history = []
    best = None
    start = 1
    if args.resume:
        state = load_checkpoint(args.resume)
        mutable = {"epochs", "patience", "device", "amp", "num_workers"}
        if any(
            value != state["config"].get(key) for key, value in config.items() if key not in mutable
        ):
            raise ValueError("resume configuration or prepared data differs from checkpoint")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        if amp and state["scaler_state"]:
            scaler.load_state_dict(state["scaler_state"])
        best = state.get("best", state)
        history = state["history"]
        start = state["epoch"] + 1
        if start > epochs:
            raise ValueError("--epochs must exceed the checkpoint epoch")
        if start - 1 - best["epoch"] >= args.patience:
            raise ValueError("checkpoint already reached early stopping for this patience")
    elif args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise ValueError("training output directory must be empty for a new run")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if best is not None:
        save_checkpoint(args.out_dir / "best.pt", best)
    for epoch in range(start, epochs + 1):
        torch.manual_seed(args.seed + epoch)
        model.train()
        if args.model == "mobilenet_v3_small":
            frozen = epoch <= args.freeze_backbone_epochs
            model.features.requires_grad_(not frozen)
            model.features.train(not frozen)
        for image, label in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=amp):
                loss = nn.functional.cross_entropy(model(image.to(device)), label.to(device))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        logits, targets = collect_logits(model.eval(), val_loader, device)
        score = macro_f1(confusion_matrix(targets, logits.argmax(axis=1), len(labels)))
        history.append({"epoch": epoch, "val_macro_f1": score})
        state = {
            "epoch": epoch,
            "config": config,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
            "history": history.copy(),
            "val_macro_f1": score,
        }
        if best is None or score > best["val_macro_f1"]:
            best = copy.deepcopy(state)
            save_checkpoint(args.out_dir / "best.pt", best)
        save_checkpoint(args.out_dir / "last.pt", {**state, "best": best})
        write_json(args.out_dir / "history.json", history)
        write_json(args.out_dir / "run_config.json", config)
        print(f"epoch={epoch} val_macro_f1={score:.6f}")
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
    args = parser.parse_args()
    if (
        min(args.epochs, args.batch_size, args.patience) < 1
        or not (math.isfinite(args.lr) and args.lr > 0)
        or min(args.freeze_backbone_epochs, args.num_workers, args.seed) < 0
    ):
        parser.error("invalid training hyperparameters")
    train(args)


if __name__ == "__main__":
    main()

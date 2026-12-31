"""Fit abstention on validation groups or score a held-out test with frozen calibration."""

import argparse
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "ml"

from .common import (  # noqa: E402
    LABELS_FILE,
    REGISTRY,
    REPO,
    classify,
    confusion_matrix,
    local_root,
    macro_f1,
    metrics,
    probabilities,
    read_json,
    read_splits,
    same_json,
    sha256,
    top_scores,
    validate_calibration,
    write_json,
)
from .prepare import (  # noqa: E402
    INVENTORY_FILES,
    LEAF_MAP,
    OFFICIAL_SPLITS,
    verify_external,
    verify_extra,
)
from .train import (  # noqa: E402
    Images,
    checkpoint_model,
    checkpoint_snapshot,
    collect_logits,
    data_fingerprint,
    rosters,
    verify_ancestry,
)


def fit_temperature(logits, targets):
    # NLL is convex in inverse temperature. Bound the fit to T in [0.05, 20].
    true = logits[np.arange(len(targets)), targets]
    low, high = 0.05, 20.0
    for _ in range(60):
        inverse = (low + high) / 2
        gradient = ((probabilities(logits, 1.0 / inverse) * logits).sum(axis=1) - true).mean()
        if gradient > 0:
            high = inverse
        else:
            low = inverse
    return 2.0 / (low + high)


def select_thresholds(logits, targets, labels, temperature):
    top, confidence, margin = top_scores(probabilities(logits, temperature))
    disease = np.array([label["health_category"] == "disease" for label in labels])
    false_healthy = disease[targets] & ~disease[top]
    best = (-math.inf, 0, 0)
    thresholds = None
    for confidence_threshold in np.linspace(0, 1, 21):
        for margin_threshold in np.linspace(0, 1, 21):
            answered = (confidence >= confidence_threshold) & (margin >= margin_threshold)
            predictions = np.where(answered, top, -1)
            score = (
                macro_f1(confusion_matrix(targets, predictions, len(labels))),
                -int((answered & false_healthy).sum()),
                int(answered.sum()),
            )
            if score > best:
                best = score
                thresholds = float(confidence_threshold), float(margin_threshold)
    return thresholds


def calibrate(logits, targets, rows, labels, seed):
    groups = sorted({row["group"] for row in rows})
    random.Random(seed).shuffle(groups)
    fit_groups = set(groups[: len(groups) // 2])
    fit = np.array([row["group"] in fit_groups for row in rows])
    # One group cannot supply independent fitting and selection sets.
    temperature = fit_temperature(logits[fit], targets[fit]) if fit_groups else 1.0
    confidence, margin = select_thresholds(logits[~fit], targets[~fit], labels, temperature)
    return {
        "temperature": temperature,
        "confidence_threshold": confidence,
        "margin_threshold": margin,
        "temperature_fit_groups": len(fit_groups),
        "threshold_selection_groups": len(groups) - len(fit_groups),
        "fallback": None if fit_groups else "single_group_fixed_temperature_1",
        "seed": seed,
    }


def evaluate(args):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    splits, split_sha = read_splits(args.splits, args.root)
    if not splits["source"]["enabled"]:
        raise ValueError("evaluation requires an enabled dataset")
    state, checkpoint_sha = checkpoint_snapshot(args.checkpoint)
    config = state["config"]
    labels = config["active_class_mapping"]
    external = splits["source"].get("role") == "external_test"
    calibration_path = args.calibration or args.out_dir / "calibration.json"
    report_path = args.out_dir / f"eval_{args.split}.json"
    if external:
        if args.split != "test" or splits["labels_sha256"] != config["labels_sha256"]:
            raise ValueError("external pools require final test mode and the same canonical map")
        if not args.training_splits:
            raise ValueError("external evaluation requires --training-splits")
        training, training_sha = read_splits(args.training_splits, args.training_root)
    else:
        training, training_sha = splits, split_sha
    inputs = {args.checkpoint.resolve(), (REPO / LABELS_FILE).resolve(), REGISTRY.resolve()}
    if training["source"]["layout"] == "plantvillage_hf":
        root = args.training_root if external else args.root
        root = root or REPO / training["source"]["default_root"]
        trusted = (*OFFICIAL_SPLITS.values(), LEAF_MAP, *INVENTORY_FILES.values())
        inputs.update((root / name).resolve() for name in trusted)
    extra_path = getattr(args, "extra_splits", None)
    for path in (args.splits, args.training_splits, extra_path):
        if path is not None:
            inputs.update((path.resolve(), path.with_name("manifest.json").resolve()))
    for output in (calibration_path, report_path):
        if output.resolve() in inputs or (
            output.exists()
            and (
                output.stat().st_nlink > 1
                or any(path.exists() and output.samefile(path) for path in inputs)
            )
        ):
            raise ValueError("evaluation artifacts must use distinct paths")
        inputs.add(output.resolve())
    verify_ancestry(config, checkpoint_sha)
    if config.get("extra_train_val_sha256") is not None:
        if extra_path is None:
            raise ValueError("mixed checkpoint requires --extra-splits")
        extra, extra_sha = read_splits(extra_path, getattr(args, "extra_root", None))
        if (
            config["extra_train_val_sha256"] != data_fingerprint(extra)
            or config.get("extra_dataset") != extra["dataset"]
            or config.get("extra_splits_sha256") != extra_sha
        ):
            raise ValueError("extra inventory differs from checkpoint")
        verify_extra(extra, training)
        if external:
            verify_external(splits["test"], extra)
    elif (
        extra_path is not None
        or config.get("extra_dataset") is not None
        or config.get("extra_splits_sha256") is not None
    ):
        raise ValueError("unexpected or missing extra inventory fingerprint")
    if external:
        if training_sha != splits["training_splits_sha256"]:
            raise ValueError("external audit used a different training inventory")
        verify_external(splits["test"], training)
        canonical = {
            label["class_index"]: label["output_index"]
            for label in labels
            if label["class_index"] is not None
        }
        indices = {
            name: canonical[index]
            for name, label in splits["labels"].items()
            if (index := label["class_index"]) in canonical
        }
    else:
        indices = {label["source_label"]: label["output_index"] for label in labels}
    if config["train_val_sha256"] != data_fingerprint(training):
        raise ValueError("prepared train/validation data differs from checkpoint")
    if not same_json(labels, rosters(training)):
        raise ValueError("checkpoint mapping differs from training roster")
    rows = splits[args.split]
    if not rows or any(row["label"] not in indices for row in rows):
        raise ValueError("evaluation needs a non-empty split containing only active labels")
    if args.split == "test":
        calibration = validate_calibration(read_json(calibration_path), checkpoint_sha)
        if calibration["splits_sha256"] != training_sha:
            raise ValueError("test requires calibration frozen on the same split artifact")
    else:
        calibration = None

    loader = DataLoader(Images(local_root(args.root), rows, indices), batch_size=32)
    logits, targets = collect_logits(checkpoint_model(state), loader, "cpu")
    if not np.isfinite(logits).all():
        raise ValueError("evaluation logits must be finite")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if calibration is None:
        calibration = calibrate(logits, targets, rows, labels, config["seed"])
        calibration.update(checkpoint_sha256=checkpoint_sha, splits_sha256=split_sha)
        calibration_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(calibration_path, calibration)
    predictions, _ = classify(logits, calibration)
    report = metrics(targets, predictions, labels)
    report.update(
        split=args.split,
        dataset=splits["dataset"],
        samples=len(rows),
        smoke=config["smoke"],
        active_class_mapping=labels,
        checkpoint_sha256=checkpoint_sha,
        calibration_sha256=sha256(calibration_path),
        splits_sha256=split_sha,
    )
    write_json(report_path, report)
    print(
        f"{args.split}: {len(rows)} samples, coverage={report['coverage']:.6f}, "
        f"macro_f1={report['macro_f1']:.6f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--training-splits", type=Path)
    parser.add_argument("--training-root", type=Path)
    parser.add_argument("--extra-splits", type=Path)
    parser.add_argument("--extra-root", type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=("val", "test"))
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    if (args.split == "test") != args.final:
        parser.error("test requires --final and validation cannot use it")
    evaluate(args)


if __name__ == "__main__":
    main()

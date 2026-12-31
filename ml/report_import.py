"""Verify a local export and import only reproducible aggregate measurements."""

import argparse
import os
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .common import (
    LABELS_FILE,
    LEGACY_CRLF,
    REPO,
    canonical_config,
    hashed_json,
    matrix_metrics,
    preprocessing,
    read_json,
    read_splits,
    reject_link,
    same_json,
    sha256,
    validate_calibration,
    write_json,
)
from .export import MAX_ABS_ERROR, check_parity, inspect_onnx
from .train import MODELS, checkpoint_model, data_fingerprint, load_checkpoint, rosters


def verified_parity(recorded, measured):
    batches = recorded.get("batches") if isinstance(recorded, dict) else None
    if not isinstance(batches, list) or len(batches) != len(measured["batches"]):
        raise ValueError("invalid candidate parity batches")
    # Floating-point errors vary by CPU. Independently enforce the same limit on both runs.
    verified = []
    for batch, fresh in zip(batches, measured["batches"], strict=True):
        error = batch.get("max_abs_error") if isinstance(batch, dict) else None
        if type(error) is not float or not 0 <= error <= MAX_ABS_ERROR:
            raise ValueError("invalid candidate parity error")
        verified.append({**fresh, "max_abs_error": error})
    return {
        **measured,
        "batches": verified,
        "max_abs_error": max(batch["max_abs_error"] for batch in verified),
    }


def import_reports(run, splits_path, source_root=None, fixtures_dir=None):
    candidate = read_json(run / "candidate_manifest.json")
    legacy = candidate["labels_sha256"] == LEGACY_CRLF
    manifest = canonical_config(candidate)
    onnx_path = run / "leaf.onnx"
    model_sha = sha256(onnx_path)
    if manifest["model"] not in MODELS or manifest["sha256"] != model_sha:
        raise ValueError("invalid candidate or ONNX digest")
    checkpoint_path = run / manifest["model"] / "best.pt"
    checkpoint = sha256(checkpoint_path)
    state = load_checkpoint(checkpoint_path)
    config = state["config"]
    splits, split_sha = read_splits(splits_path, source_root)
    labels = rosters(splits)
    if (
        config["smoke"] is not False
        or manifest["smoke"] is not False
        or config["train_val_sha256"] != data_fingerprint(splits)
        or not same_json(config["active_class_mapping"], labels)
        or not same_json(config["preprocessing"], preprocessing())
        or config["labels_file"] != LABELS_FILE
        or config["model"] != manifest["model"]
        or config["dataset"] != splits["dataset"]
        or not splits["source"]["enabled"]
        or type(config["seed"]) is not int
        or config["seed"] < 0
    ):
        raise ValueError("checkpoint configuration differs from audited run or is smoke")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        model = checkpoint_model(state)
    except (KeyError, TypeError, RuntimeError) as error:
        raise ValueError("missing or incompatible checkpoint weights") from error
    interface = inspect_onnx(onnx_path, len(labels))
    calibration_path = run / "eval/calibration.json"
    calibration, calibration_sha = hashed_json(calibration_path)
    numeric = ("temperature", "confidence_threshold", "margin_threshold")
    if any(type(calibration.get(key)) is not float for key in numeric):
        raise ValueError("invalid candidate calibration")
    validate_calibration(calibration, checkpoint)
    groups = len({row["group"] for row in splits["val"]})
    expected_calibration = {
        **{key: calibration[key] for key in numeric},
        "checkpoint_sha256": checkpoint,
        "splits_sha256": split_sha,
        "temperature_fit_groups": groups // 2,
        "threshold_selection_groups": groups - groups // 2,
        "fallback": None if groups > 1 else "single_group_fixed_temperature_1",
        "seed": config["seed"],
    }
    if (
        not same_json(calibration, expected_calibration)
        or not 0.05 <= calibration["temperature"] <= 20
        or (groups == 1 and calibration["temperature"] != 1.0)
        or splits["labels_sha256"] not in (config["labels_sha256"], LEGACY_CRLF)
    ):
        raise ValueError("candidate, calibration or split provenance mismatch")

    expected = {
        "status": "candidate_pending_field_validation",
        "model_version": None,
        "model_file": "leaf.onnx",
        "model": config["model"],
        "sha256": model_sha,
        "checkpoint_sha256": checkpoint,
        "labels_file": LABELS_FILE,
        "labels_sha256": config["labels_sha256"],
        **{k: config[k] for k in ("legacy_labels_sha256_crlf",) if k in config},
        "active_class_mapping": labels,
        "preprocessing": preprocessing(),
        "calibration": expected_calibration,
        **interface,
        "dataset": splits["dataset"],
        "smoke": False,
        "metrics": None,
        "download_url": None,
        "calibration_sha256": calibration_sha,
        "splits_sha256": split_sha,
    }
    if legacy:
        for key in ("download_url", "calibration_sha256", "splits_sha256"):
            manifest.setdefault(key, expected[key])
    parity = manifest.pop("parity", None)
    if not same_json(manifest, expected) or not same_json(
        candidate["active_class_mapping"], labels
    ):
        raise ValueError("invalid candidate manifest")
    measured_parity = check_parity(model, onnx_path, calibration, fixtures_dir)
    expected["parity"] = verified_parity(parity, measured_parity)
    if not same_json(parity, expected["parity"]):
        raise ValueError("invalid candidate parity")
    summaries, digests = {}, {}
    for part in ("val", "test"):
        path = run / "eval" / f"eval_{part}.json"
        report, digests[part] = hashed_json(path)
        # The original T4 reports bind the split indirectly via the calibration bytes.
        if (
            report["split"] != part
            or report["checkpoint_sha256"] != checkpoint
            or report["calibration_sha256"] != calibration_sha
            or report.get("splits_sha256", split_sha if legacy else None) != split_sha
            or any(
                not same_json(report[k], candidate[k])
                for k in ("dataset", "smoke", "active_class_mapping")
            )
        ):
            raise ValueError(f"{part} report provenance mismatch")
        matrix = np.asarray(report["confusion_matrix"])
        size = len(splits[part])
        if (
            not size
            or matrix.shape != (len(labels), len(labels) + 1)
            or matrix.dtype.kind not in "iu"
            or np.any((matrix < 0) | (matrix > size))
        ):
            raise ValueError(f"invalid {part} confusion matrix")
        measured = matrix_metrics(matrix, labels)
        counts = Counter(row["label"] for row in splits[part])
        if (
            report["samples"] != size
            or int(matrix.sum()) != size
            or measured["class_counts"] != [counts[row["source_label"]] for row in labels]
            or not same_json({key: report[key] for key in measured}, measured)
        ):
            raise ValueError(f"inconsistent {part} measurements")
        summaries[part] = {
            "samples": size,
            **{
                key: measured[key]
                for key in (
                    "macro_f1",
                    "answered",
                    "coverage",
                    "error_among_answered",
                    "false_healthy",
                )
            },
        }
    return {
        **expected,
        "report_sha256": digests,
        "metrics": summaries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--fixtures-dir", type=Path)
    args = parser.parse_args()
    manifest = import_reports(args.run, args.splits, args.root, args.fixtures_dir)
    output = REPO / "model/manifest.json"
    inputs = (
        args.splits,
        args.splits.with_name("manifest.json"),
        args.run / "candidate_manifest.json",
        args.run / "leaf.onnx",
        args.run / manifest["model"] / "best.pt",
        args.run / "eval/calibration.json",
        args.run / "eval/eval_val.json",
        args.run / "eval/eval_test.json",
        REPO / LABELS_FILE,
    )
    if output.exists() or output.is_symlink():
        if reject_link(output).st_nlink > 1 or any(
            output.resolve() == path.resolve() or (path.exists() and output.samefile(path))
            for path in inputs
        ):
            raise ValueError("import manifest must be distinct from input artifacts")
    if not output.exists() or not same_json(read_json(output), manifest):
        with NamedTemporaryFile(dir=output.parent, delete=False) as temporary:
            staged = Path(temporary.name)
        try:
            write_json(staged, manifest)
            os.replace(staged, output)
        finally:
            staged.unlink(missing_ok=True)
    print("Verified checkpoint, split audit, calibration and both evaluation reports.")


if __name__ == "__main__":
    main()

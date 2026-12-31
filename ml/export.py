"""Export an independently checked, single-file ONNX candidate."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "ml"

from .common import (  # noqa: E402
    IMAGE_EXTENSIONS,
    SIZE,
    classify,
    image_bytes,
    local_file,
    local_root,
    open_image,
    preprocess,
    read_json,
    sha256,
    validate_calibration,
    write_json,
)
from .train import checkpoint_model, load_checkpoint  # noqa: E402

MAX_ABS_ERROR = 1e-4


class Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return self.model(image)


def parity_inputs(fixtures_dir):
    rng = np.random.default_rng(42)
    images = [
        preprocess(Image.fromarray(rng.integers(0, 256, size=shape, dtype=np.uint8)))
        for shape in ((97, 229, 3), (233, 101, 3))
    ]
    yield "synthetic_batch_1", images[0]
    yield "synthetic_batch_2", np.concatenate(images)
    if fixtures_dir is not None:
        root = local_root(fixtures_dir)
        for index, path in enumerate(sorted(root.iterdir())):
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                with open_image(image_bytes(local_file(root, path.name))) as image:
                    yield f"fixture_{index}", preprocess(image)


def inspect_onnx(path, classes):
    graph = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(graph)
    (opset,) = (entry.version for entry in graph.opset_import if entry.domain == "")
    (image,) = graph.graph.input
    (logits,) = graph.graph.output
    for value, name, shape in ((image, "image", [3, SIZE, SIZE]), (logits, "logits", [classes])):
        tensor = value.type.tensor_type
        if (
            value.name != name
            or tensor.elem_type != onnx.TensorProto.FLOAT
            or [dim.dim_value for dim in tensor.shape.dim] != [0, *shape]
        ):
            raise ValueError("unexpected ONNX interface")
    return {"opset": opset, "input_name": image.name, "output_name": logits.name}


def check_parity(model, path, calibration, fixtures_dir):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        path.read_bytes(), sess_options=options, providers=["CPUExecutionProvider"]
    )
    results = []
    total = changes = 0
    for name, images in parity_inputs(fixtures_dir):
        with torch.inference_mode():
            expected = model(torch.from_numpy(images)).numpy()
        (actual,) = session.run(["logits"], {"image": images})
        if actual.shape != expected.shape or not (
            np.isfinite(actual).all() and np.isfinite(expected).all()
        ):
            raise ValueError(f"invalid parity logits for {name}")
        error = float(np.max(np.abs(expected - actual)))
        agreement = expected.argmax(axis=1) == actual.argmax(axis=1)
        if not agreement.all() or error > MAX_ABS_ERROR:
            raise ValueError(
                f"ONNX parity failed for {name}: max_abs_error={error:g}, "
                f"label_agreement={agreement.mean():g}"
            )
        changed = (
            None
            if calibration is None
            else int(
                np.count_nonzero(
                    classify(expected, calibration)[1] != classify(actual, calibration)[1]
                )
            )
        )
        if changed:
            raise ValueError("ONNX parity changed a calibrated decision")
        total += len(images)
        changes += changed or 0
        results.append(
            {
                "input": name,
                "batch_size": len(images),
                "max_abs_error": error,
                "label_agreement": float(agreement.mean()),
                "near_threshold_changes": changed,
            }
        )
    return {
        "provider": "CPUExecutionProvider",
        "examples": total,
        "max_abs_error": max(run["max_abs_error"] for run in results),
        "label_agreement": 1.0,
        "near_threshold_changes": None if calibration is None else changes,
        "batches": results,
    }


def export(args):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    state = load_checkpoint(args.checkpoint)
    inputs = {args.checkpoint.resolve()}
    if args.calibration:
        inputs.add(args.calibration.resolve())
    if splits := getattr(args, "splits", None):
        inputs.update((splits.resolve(), splits.with_name("manifest.json").resolve()))
    for output in (args.out, args.manifest_out):
        if output is None:
            continue
        # An undeclared split or audit can also share an existing output's inode.
        if output.resolve() in inputs or (
            output.exists()
            and (
                any(path.exists() and output.samefile(path) for path in inputs)
                or output.stat().st_nlink > 1
            )
        ):
            raise ValueError("export artifacts must use distinct paths")
        inputs.add(output.resolve())
    model = Logits(checkpoint_model(state)).eval()
    config = state["config"]
    checkpoint_sha = sha256(args.checkpoint)
    calibration = None
    if args.calibration:
        calibration = validate_calibration(read_json(args.calibration), checkpoint_sha)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as directory:
        path = Path(directory) / args.out.name
        torch.onnx.export(
            model,
            (torch.zeros(2, 3, SIZE, SIZE),),
            path,
            dynamo=True,
            dynamic_shapes={"image": {0: torch.export.Dim("batch", min=1)}},
            input_names=["image"],
            output_names=["logits"],
            external_data=False,
            opset_version=args.opset,
        )
        if set(Path(directory).iterdir()) != {path}:
            raise ValueError("export must produce a single ONNX file")
        interface = inspect_onnx(path, len(config["active_class_mapping"]))
        opset = interface["opset"]
        if opset != args.opset:
            raise ValueError(f"export produced opset {opset}, requested {args.opset}")
        parity = check_parity(model, path, calibration, args.fixtures_dir)
        model_hash = sha256(path)
        path.replace(args.out)
    if args.manifest_out:
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        write_json(
            args.manifest_out,
            {
                "status": "candidate_pending_field_validation",
                "model_version": None,
                "model_file": args.out.name,
                "model": config["model"],
                "sha256": model_hash,
                "checkpoint_sha256": checkpoint_sha,
                "labels_file": config["labels_file"],
                "labels_sha256": config["labels_sha256"],
                **{k: config[k] for k in ("legacy_labels_sha256_crlf",) if k in config},
                "active_class_mapping": config["active_class_mapping"],
                "preprocessing": config["preprocessing"],
                "calibration": calibration,
                "calibration_sha256": sha256(args.calibration) if calibration else None,
                "splits_sha256": calibration["splits_sha256"] if calibration else None,
                "download_url": None,
                **interface,
                "parity": parity,
                "dataset": config["dataset"],
                "smoke": config["smoke"],
                "metrics": None,
            },
        )
    print(
        f"ONNX parity: examples={parity['examples']}, max_abs_error={parity['max_abs_error']:.6g}, "
        f"label_agreement={parity['label_agreement']:.1f}, "
        f"near_threshold_changes={parity['near_threshold_changes']}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--splits", type=Path, help="Protect splits and their adjacent audit")
    parser.add_argument("--manifest-out", type=Path)
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--fixtures-dir", type=Path)
    args = parser.parse_args()
    export(args)


if __name__ == "__main__":
    main()

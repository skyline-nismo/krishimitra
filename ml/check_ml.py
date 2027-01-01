"""Standalone checks using generated images and the isolated ML environment."""

import json
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "ml"

from .common import (  # noqa: E402
    LABELS_FILE,
    LEGACY_CRLF,
    REPO,
    class_counts,
    classify,
    labels_sha256,
    metrics,
    preprocess,
    preprocessing,
    read_json,
    read_splits,
    sha256,
    verify_label_digests,
    write_json,
)
from .prepare import (  # noqa: E402
    INVENTORY_FILES,
    PARTITIONS,
    REGISTRY,
    group_partitions,
    original_stem,
    photo_id,
    photo_keys,
    v1_photo_id,
    verify_audit,
    verify_external,
    verify_extra,
    verify_isolation,
)
from .report_import import import_reports  # noqa: E402

DISEASE = "Apple___Black_rot"
HEALTHY = "Apple___healthy"


class PipelineChecks(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.root = self.work / "images"
        self.sequence = 0

    def image(self, path):
        self.sequence += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        colors = (self.sequence, 80, 170)
        Image.new("RGB", (37 + self.sequence, 25), colors).save(path)
        return path

    def command(self, script, *arguments, succeeds=True):
        result = subprocess.run(
            [sys.executable, str(REPO / "ml" / f"{script}.py"), *map(str, arguments)],
            cwd=self.work,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=180,
        )
        self.assertEqual(result.returncode == 0, succeeds, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def plant_fixture(self, *, edge_cases=False, labels=(DISEASE, HEALTHY)):
        partitions = {"train": [], "test": []}
        leaf_map = {}

        def add(label, stem, partition, group=None):
            relative = f"raw/color/{label}/id-{self.sequence}___{stem}"
            self.image(self.root / relative)
            partitions[partition].append(relative)
            if group:
                leaf_map[Path(stem).stem] = [group]
            return relative

        for label in labels:
            name = label.replace("___", "-")
            for index in range(5):
                add(label, f"{name} sample{index}.png", "train", f"{label}:::{index}")
            add(label, f"{name} test.png", "test", f"{label}:::test")
        if edge_cases:
            add(DISEASE, "alias_final_masked.JPG", "train")
            leaf_map["alias"] = ["Apple_Frogeye Spot:::31.0"]
            add(DISEASE, "CrossAlias.JPG", "train", "Apple_Frogeye Spot:::32.0")
            add(DISEASE, "CrossAliasTest.JPG", "test", "Apple_Frogeye Spot:::32.0")
            add(DISEASE, "RS_GLSp 7321.JPG", "train")
            add(DISEASE, "RS_GLSp 7321_flip_horizontal_2_3 CoPy.JPG", "train")
            add(HEALTHY, "Shared.JPG", "train")
            add(HEALTHY, "Shared_rot_90_deg_final_masked.JPG", "test")
            duplicate = add(HEALTHY, "DuplicateA.png", "train")
            duplicate_test = add(HEALTHY, "DuplicateB.png", "test")
            shutil.copyfile(self.root / duplicate, self.root / duplicate_test)
            with (self.root / add(HEALTHY, "Quirk.JPG", "test")).open("ab") as stream:
                stream.write(b"trailing fixture bytes")
            broken = self.root / add(HEALTHY, "Broken.JPG", "test")
            broken.write_bytes(broken.read_bytes()[:25])
            partitions["train"].append(f"raw/color/{HEALTHY}/../escape.png")
            partitions["train"].append(f"raw/color/{HEALTHY}/..\\escape.png")
        (self.root / "splits").mkdir()
        for part, paths in partitions.items():
            (self.root / f"splits/color_{part}.txt").write_text("\n".join(paths), encoding="utf-8")
        (self.root / "leaf_grouping").mkdir()
        write_json(self.root / "leaf_grouping/leaf-map.json", leaf_map)

    def prepare(self, name, output, *args, succeeds=True):
        return self.command(
            "prepare",
            "--dataset",
            name,
            "--root",
            self.root,
            "--out-dir",
            output,
            *args,
            succeeds=succeeds,
        )

    def test_label_digest_normalizes_line_endings(self):
        lf = (REPO / LABELS_FILE).read_bytes().replace(b"\r\n", b"\n")
        crlf = lf.replace(b"\n", b"\r\n")
        self.assertNotEqual(lf, crlf)
        self.assertEqual(labels_sha256(lf), labels_sha256(crlf))

    def test_digest_verification_single_pass(self):
        lf = (REPO / LABELS_FILE).read_bytes().replace(b"\r\n", b"\n")
        labels = json.loads(lf)
        labels["labels"].reverse()
        digest = labels_sha256(lf)
        for expected in (digest, LEGACY_CRLF):
            config = {"labels_sha256": expected, "labels_sha256_lf": digest}
            for data in (lf, lf.replace(b"\n", b"\r\n")):
                self.assertEqual(verify_label_digests(config, data)["labels_sha256"], digest)
            for data in (
                lf.replace(b"\n", b"\r\r\n"),
                lf.replace(b"Apple", b"apple", 1),
                (json.dumps(labels, indent=2, ensure_ascii=False) + "\n").encode(),
            ):
                with self.assertRaises(ValueError):
                    verify_label_digests(config, data)
            for key in ("labels_sha256_lf", "labels_sha256_crlf", "legacy_labels_sha256_crlf"):
                with self.assertRaises(ValueError):
                    verify_label_digests({**config, key: "0" * 64}, lf)

    def test_plantdoc_aliases(self):
        self.plant_fixture()
        primary = self.work / "primary"
        self.prepare("plantvillage", primary)
        primary_root, self.root = self.root, self.work / "doc"
        aliases = (
            "Apple Scab Leaf",
            "Apple rust leaf",
            "Apple leaf",
            "Blueberry leaf",
            "Cherry leaf",
            "Corn Gray leaf spot",
            "Corn rust leaf",
            "Corn leaf blight",
            "grape leaf black rot",
            "grape leaf",
            "Peach leaf",
            "Bell_pepper leaf spot",
            "Bell_pepper leaf",
            "Potato leaf early blight",
            "Potato leaf late blight",
            "Raspberry leaf",
            "Soyabean leaf",
            "Squash Powdery mildew leaf",
            "Strawberry leaf",
            "Tomato leaf bacterial spot",
            "Tomato Early blight leaf",
            "Tomato leaf late blight",
            "Tomato mold leaf",
            "Tomato Septoria leaf spot",
            "Tomato two spotted spider mites leaf",
            "Tomato leaf yellow virus",
            "Tomato leaf mosaic virus",
            "Tomato leaf",
        )
        overlaps = read_json(REPO / LABELS_FILE)["crosswalk"]["overlaps"]
        expected = {alias: overlaps.get(alias) for alias in aliases}
        self.assertEqual(sum(index is not None for index in expected.values()), 12)
        expected.update(
            {
                "_Apple_Scab_Leaf_": 0,
                "Apple__  Scab___Leaf": 0,
                "__Apple_ rust  leaf_": None,
                "_Apple___leaf_": None,
            }
        )
        for alias in expected:
            for _ in range(3):
                self.image(self.root / alias / f"doc{self.sequence}.png")
        for role in ("plantdoc", "plantdoc_train"):
            if role == "plantdoc_train":
                self.root = self.root.rename(self.work / "train")
            output = self.work / role
            self.prepare(
                role,
                output,
                "--training-splits",
                primary / "splits.json",
                "--training-root",
                primary_root,
            )
            splits, _ = read_splits(output / "splits.json", self.root)
            rows = [row for part in PARTITIONS for row in splits[part]]
            quarantine = read_json(output / "manifest.json")["quarantine"]
            for alias, index in expected.items():
                with self.subTest(role=role, alias=alias):
                    accepted = [
                        splits["labels"][r["label"]]["class_index"]
                        for r in rows
                        if r["source_label"] == alias
                    ]
                    self.assertEqual(accepted, [] if index is None else [index] * 3)
                    self.assertEqual(
                        sum(r["source_label"] == alias for r in quarantine),
                        3 if index is None else 0,
                    )

        # The application parser requires Python 3.14, the ML job uses 3.11.
        python = (
            REPO / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        )
        if sys.version_info >= (3, 14):  # noqa: UP036 - ML also runs on Python 3.11
            python = Path(sys.executable)
        if not python.is_file():
            self.skipTest("canonical parser comparison requires the application environment")
        result = subprocess.check_output(
            [
                str(python),
                "-c",
                (
                    "import json, sys\n"
                    "from src.krishimitra.ml.dataset import parse_plantdoc\n"
                    "print(json.dumps({r['source_label']:r['class_index'] "
                    "for r in parse_plantdoc(sys.argv[1])}))"
                ),
                str(self.root),
            ],
            cwd=REPO,
            text=True,
        )
        self.assertEqual(json.loads(result), expected)

    def test_plantdoc_official_holdout(self):
        base = self.root
        for part in ("train", "test", "plantdoc", "plantdoc_train", "plantdoc_test"):
            self.image(base / part / "Apple healthy" / f"{part}.png")
        for role, forbidden in (
            ("plantdoc_train", ("test", "plantdoc_test", "plantdoc")),
            ("plantdoc", ("train", "plantdoc_train")),
        ):
            for root in (base, *(base / name for name in forbidden)):
                with self.subTest(role=role, root=root.name):
                    self.root = root
                    output = self.work / "prepared"
                    result = self.prepare(
                        role, output, "--training-splits", self.work / "unused", succeeds=False
                    )
                    self.assertIn(f"upstream {forbidden[0]} folder", result)
                    self.assertFalse(output.exists())

    def test_plantdoc_replay(self):
        self.root = self.work / "train"
        for i in range(4):
            self.image(self.root / "Apple healthy" / f"doc{i}.png")
        output = self.work / "extra"
        self.prepare("plantdoc_train", output)
        path, audit_path = output / "splits.json", output / "manifest.json"
        original, audit = read_json(path), read_json(audit_path)
        read_splits(path, self.root)
        for name in ("test", "plantdoc_test", "unverified"):
            wrong = self.work / name
            shutil.copytree(self.root, wrong)
            with self.assertRaisesRegex(ValueError, "upstream test|source folder"):
                read_splits(path, wrong)
        for case in ("label", "folder"):
            splits, manifest = deepcopy(original), deepcopy(audit)
            manifest["labels_file"] = splits["labels_file"] = "renamed.json"
            if case == "label":
                for data in (splits, manifest):
                    data["labels"][HEALTHY]["class_index"] = 0
            else:
                row = splits["train"][0]
                row["path"] = row["path"].replace("Apple healthy", "Apple rust leaf")
            write_json(path, splits)
            write_json(audit_path, {**manifest, "splits_sha256": sha256(path)})
            with self.assertRaisesRegex(ValueError, "canonical map|source folder"):
                read_splits(path, self.root)

    def test_cross_inventory_boundaries(self):
        def inventory(prefix):
            rows = {"source": {"enabled": True}}
            for part in PARTITIONS:
                name = prefix + part
                path = self.image(self.root / f"{name}.png")
                rows[part] = [{"sha256": sha256(path), "path": path.name, "group": name}]
            return rows

        primary, extra = inventory("pv"), inventory("doc")
        verify_extra(extra, primary)
        for source in (primary, extra):
            for part in PARTITIONS:
                row = source[part][0]
                renamed = self.work / "renamed.png"
                shutil.copyfile(self.root / row["path"], renamed)
                view = self.work / (photo_id(row) + "_flip.jpg")
                with Image.open(self.root / row["path"]) as image:
                    image.save(view)
                self.assertNotEqual(sha256(view), row["sha256"])
                for conflict in (
                    row,
                    {"path": renamed.name, "sha256": sha256(renamed), "group": "different"},
                    {"path": view.name, "sha256": sha256(view), "group": "different"},
                    {"path": "other.png", "sha256": "0" * 64, "group": row["group"].upper()},
                ):
                    with self.assertRaisesRegex(ValueError, "external test overlaps"):
                        verify_external([conflict], source)
                    if source is primary:
                        for dest in PARTITIONS:
                            with (
                                self.subTest(source=part, dest=dest),
                                self.assertRaisesRegex(ValueError, "extra dataset overlaps"),
                            ):
                                verify_extra({**extra, dest: [conflict]}, primary)

    def test_capture_and_augmentation_ids(self):
        def pool(name, group):
            row = {"path": name, "sha256": group * 64, "group": group}
            if name.startswith("raw/color/"):
                row.update(grouping="leaf_map", source_label=HEALTHY)
            row["source_photo_id"] = photo_id(row)
            self.assertIn(("photo", row["source_photo_id"]), photo_keys(row, photo_id(row)))
            return {"source": {"enabled": True}, "train": [row], "val": [], "test": []}

        first = f"raw/color/{HEALTHY}/01234567-89ab-cdef-0123-456789abcdef___"
        second = f"raw/color/{HEALTHY}/abcdef01-89ab-cdef-0123-456789abcdef___"
        for left, right in (
            ("leaf.jpg", "leaf_flip.jpg"),
            ("leaf.jpg", "leaf___flip.jpg"),
            ("leaf.jpg", "leaf___flip___rot_90_deg_2.png"),
            ("leaf.jpg", "leaf___flip___rot_90__deg_2.JPG"),
            ("leaf___crop_1.jpg", "leaf___flip.jpg"),
            ("IMG_1234.jpg", "IMG_1234___flip.jpg"),
            ("IMG_1234.jpg", "IMG_1234___flip__horizontal.JPG"),
            ("IMG_1234.jpg", "IMG_1234___rot_90_deg_2.jpg"),
            ("id7.jpg", "id7___flip.jpg"),
            (first + "leaf.jpg", first + "leaf_flip.jpg"),
            (first + "leaf.jpg", first + "another.jpg"),
            (first + "leaf.jpg", "Apple healthy/" + Path(first).name + "other.jpg"),
            (first + "leaf.jpg", first + "flip.JPG"),
            (
                "raw/color/apple/abcdef0123456789___left.jpg",
                "raw/color/apple/abcdef0123456789___right.jpg",
            ),
        ):
            primary, extra = pool(left, "a"), pool(right, "b")
            for stored in (True, False):
                if not stored:
                    for data in (primary, extra):
                        del data["train"][0]["source_photo_id"]
                with self.subTest(left=left, right=right, stored=stored):
                    with self.assertRaisesRegex(ValueError, "extra dataset overlaps"):
                        verify_extra(extra, primary)
                    with self.assertRaisesRegex(ValueError, "external test overlaps"):
                        verify_external(extra["train"], primary)
        for left, right in (
            ("IMG_1234.jpg", "IMG_5678.jpg"),
            ("20260105___rose.jpg", "20260611___rose.jpg"),
            ("IMG_1234___rose.jpg", "IMG_1234___apple.jpg"),
            ("north___leaf.jpg", "south___leaf.jpg"),
            (first + "leaf.jpg", second + "leaf.jpg"),
        ):
            with self.subTest(left=left, right=right):
                primary, extra = pool(left, "a"), pool(right, "b")
                verify_extra(extra, primary)
                verify_external(extra["train"], primary)

    def mixed_args(self):
        self.plant_fixture()
        primary = self.work / "primary"
        self.prepare("plantvillage", primary)
        primary_root, self.root = self.root, self.work / "plantdoc_train"
        for i in range(5):
            self.image(self.root / "Apple healthy" / f"field{i}.png")
        extra = self.work / "extra"
        self.prepare("plantdoc_train", extra)
        return SimpleNamespace(
            splits=primary / "splits.json",
            root=primary_root,
            extra_splits=extra / "splits.json",
            extra_root=self.root,
            model="cnn",
            out_dir=self.work / "run",
            resume=None,
            smoke=False,
            device="cpu",
            amp=False,
            no_pretrained=False,
            seed=42,
            num_workers=0,
            freeze_backbone_epochs=0,
            patience=5,
            lr=0.001,
            epochs=2,
            batch_size=32,
            epoch_samples=1,
            augment_profile="field",
            label_smoothing=0.1,
            weight_decay=0.02,
            cosine_lr=True,
            extra_fraction=0.4,
            extra_val_weight=0.6,
        )

    def test_mixed_resume_and_counts(self):
        import torch

        from . import train

        torch.set_num_threads(2)
        args = self.mixed_args()
        initial = self.work / "initial"
        args.epochs = 1
        with patch.object(args, "out_dir", initial):
            train.train(args)
        args.epochs = 2
        args.amp = True
        args.patience = 7
        args.init_from = initial / "best.pt"
        sampled = []
        original = train.WeightedRandomSampler.__iter__
        publish = train.publish_generation

        def capture(sampler):
            sampled.append(list(original(sampler)))
            return iter(sampled[-1])

        def snapshot(root, state, best, previous):
            hashes = publish(root, state, best, previous)
            if not restart.exists():
                shutil.copytree(root, restart)
            return hashes

        for batch, requested, effective in (
            (32, 1, 2),
            (32, 32, 32),
            (32, 33, 34),
            (32, 65, 66),
            (64, 33, 33),
            (64, 65, 66),
            (64, 1, 2),
        ):
            with self.subTest(batch=batch, requested=requested):
                sampled.clear()
                args.batch_size = batch
                args.cosine_lr = (batch, requested) != (64, 1)
                args.epoch_samples = requested
                args.out_dir = self.work / f"run{batch}-{requested}"
                restart = self.work / f"restart{batch}-{requested}"
                with (
                    patch.object(args, "extra_splits", None),
                    patch.object(args, "extra_root", None),
                    self.assertRaisesRegex(ValueError, "epoch-samples"),
                ):
                    train.train(args)
                with (
                    patch.object(train.WeightedRandomSampler, "__iter__", capture),
                    patch.object(train, "publish_generation", snapshot),
                ):
                    train.train(args)
                    resumed = SimpleNamespace(**vars(args))
                    resumed.out_dir = restart
                    resumed.resume = restart / "last.pt"
                    resumed.init_from = None
                    if requested == 1:
                        self.check_resume_guards(resumed)
                    train.train(resumed)
                self.assertEqual(list(map(len, sampled)), [effective] * 3)
                self.assertEqual(sampled[-1], sampled[-2])
                config = read_json(restart / "run_config.json")
                self.assertEqual(config["requested_epoch_samples"], requested)
                self.assertEqual(config["effective_epoch_samples"], effective)
                self.assertEqual(config["init_from_checkpoint_sha256"], sha256(args.init_from))
                self.assertEqual(config, read_json(args.out_dir / "run_config.json"))
                self.assertEqual(
                    read_json(restart / "history.json"), read_json(args.out_dir / "history.json")
                )
                full, resumed_state = (
                    train.load_checkpoint(root / "last.pt") for root in (args.out_dir, restart)
                )
                for key in ("model_state", "optimizer_state", "scheduler_state", "history"):
                    torch.testing.assert_close(full[key], resumed_state[key], rtol=0, atol=0)

    def check_resume_guards(self, args):
        import torch

        from .train import train

        for change in (
            {"extra_splits": None, "extra_root": None, "epoch_samples": None},
            {"augment_profile": "default"},
            {"label_smoothing": 0.0},
            {"weight_decay": 0.01},
            {"cosine_lr": not args.cosine_lr},
            {"epochs": 3},
            {"epochs": 25},
            {"patience": 5},
            {"device": "auto"},
            {"amp": False},
            {"num_workers": 1},
            {"no_pretrained": True},
            {"extra_fraction": 0.35},
            {"extra_val_weight": 0.5},
            {"epoch_samples": 2},
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "configuration"):
                train(SimpleNamespace(**{**vars(args), **change}))
        if not args.cosine_lr:
            return
        checkpoint = args.resume.read_bytes()
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        for saved in (None, {**state["scheduler_state"], "T_max": 3}):
            torch.save({**state, "scheduler_state": saved}, args.resume)
            with self.assertRaisesRegex(ValueError, "scheduler"):
                train(args)
        args.resume.write_bytes(checkpoint)

    def test_resume_output_protection(self):
        from .train import resume_state, train

        args = self.mixed_args()
        args.epochs = 1
        train(args)
        args.resume = args.out_dir / "last.pt"
        other = self.work / "other"
        other.mkdir()
        (other / "keep.txt").write_bytes(b"unchanged")
        with self.assertRaisesRegex(ValueError, "last.pt"):
            resume_state(SimpleNamespace(out_dir=other, resume=other / "last.pt"))
        self.assertEqual(
            {p.name: p.read_bytes() for p in other.iterdir()}, {"keep.txt": b"unchanged"}
        )
        unrelated = self.work / "unrelated"
        shutil.copytree(args.out_dir, unrelated)
        before = {p.name: p.read_bytes() for p in unrelated.iterdir()}
        with (
            patch.object(args, "out_dir", unrelated),
            self.assertRaisesRegex(ValueError, "last.pt"),
        ):
            train(args)
        self.assertEqual({p.name: p.read_bytes() for p in unrelated.iterdir()}, before)
        best = args.out_dir / "best.pt"
        best.unlink()
        with self.assertRaisesRegex(ValueError, "missing best.pt"):
            train(args)
        best.write_bytes(args.resume.read_bytes())
        replaced = {p.name: p.read_bytes() for p in args.out_dir.iterdir()}
        with self.assertRaisesRegex(ValueError, "best.pt differs"):
            train(args)
        self.assertEqual({p.name: p.read_bytes() for p in args.out_dir.iterdir()}, replaced)
        best.write_bytes(before["best.pt"])
        for name in before:
            path = args.out_dir / name
            link = self.work / name
            link.hardlink_to(path)
            with self.assertRaisesRegex(ValueError, "linked"):
                train(args)
            self.assertEqual(link.read_bytes(), before[name])
            link.unlink()
        history = args.out_dir / "history.json"
        target = self.work / "original.json"
        history.rename(target)
        try:
            history.symlink_to(target)
        except OSError as error:
            if getattr(error, "winerror", None) != 1314:
                raise
            # Windows without symlink privilege still exercises the lstat rejection.
            print("Live file symlink unavailable (Windows 1314), exercising simulated lstat")
            history.write_bytes(before["history.json"])
            lstat = Path.lstat

            def linked(path):
                return SimpleNamespace(st_mode=stat.S_IFLNK) if path == history else lstat(path)

            with patch.object(Path, "lstat", linked), self.assertRaisesRegex(ValueError, "linked"):
                train(args)
            history.unlink()
        else:
            with self.assertRaisesRegex(ValueError, "linked"):
                train(args)
            self.assertEqual(target.read_bytes(), before["history.json"])
            history.unlink()
        target.rename(history)
        lstat = Path.lstat

        def reparse(path):
            if path == history:
                return SimpleNamespace(
                    st_mode=stat.S_IFREG, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT
                )
            return lstat(path)

        with patch.object(Path, "lstat", reparse), self.assertRaisesRegex(ValueError, "linked"):
            train(args)
        self.assertEqual({p.name: p.read_bytes() for p in args.out_dir.iterdir()}, before)

    def test_resume_linked_parent(self):
        from .train import resume_state

        parent = self.work / "parent"
        (parent / "run").mkdir(parents=True)
        link = self.work / "linked"
        try:
            link.symlink_to(parent, target_is_directory=True)
            kind = "symlink"
        except OSError as error:
            if sys.platform != "win32":
                self.skipTest(f"directory symlinks unavailable (errno {error.errno})")
            import _winapi

            try:
                _winapi.CreateJunction(str(parent), str(link))
                kind = "junction"
            except (AttributeError, OSError) as junction_error:
                self.skipTest(f"Windows links unavailable ({type(junction_error).__name__})")
        root = link / "run"
        with self.assertRaisesRegex(ValueError, "linked"):
            resume_state(SimpleNamespace(resume=root / "last.pt", out_dir=root))
        print(f"Rejected live parent directory {kind}")

    def test_generation_recovery(self):
        import torch

        from . import train

        torch.set_num_threads(2)
        args = self.mixed_args()
        args.epochs = 3
        prior = self.work / "prior"
        publish = train.publish_generation

        def capture(root, state, best, previous):
            if state["epoch"] == 2 and args.resume is not None:
                # Exercise all four targets even if the fixture's validation score ties.
                return publish(root, state, state, previous)
            hashes = publish(root, state, best, previous)
            if state["epoch"] == 1:
                shutil.copytree(root, prior)
            return hashes

        with patch.object(train, "publish_generation", capture):
            train.train(args)
        before = train.artifact_hashes(prior)
        stage = train.stage_file
        replace = train.replace_artifact

        def interrupted_stage(directory, name, value):
            if name == failure:
                (directory / name).write_bytes(b"partial")
                raise OSError("staging interrupted")
            return stage(directory, name, value)

        def interrupted_replace(root, name, source, destination):
            result = replace(root, name, source, destination)
            if name == failure:
                raise OSError("publish interrupted")
            return result

        for staging, failure in [(True, "history.json"), (True, "commit.json")] + [
            (False, name) for name in train.ARTIFACTS
        ]:
            with self.subTest(failure=failure, staging=staging):
                root = self.work / (("stage-" if staging else "publish-") + failure)
                shutil.copytree(prior, root)
                sentinel = root / "unrelated.txt"
                sentinel.write_bytes(b"unrelated")
                args.out_dir, args.resume = root, root / "last.pt"
                fault = (
                    patch.object(train, "stage_file", interrupted_stage)
                    if staging
                    else patch.object(train, "replace_artifact", interrupted_replace)
                )
                with (
                    patch.object(train, "publish_generation", capture),
                    fault,
                    self.assertRaisesRegex(OSError, "interrupted"),
                ):
                    train.train(args)
                if staging:
                    self.assertEqual(train.artifact_hashes(root), before)
                    self.assertFalse((root / train.PENDING).exists())
                    expected = before
                else:
                    pending = root / train.PENDING
                    expected = read_json(pending / "commit.json")["updated"]
                    if failure == "best.pt":
                        partial = train.artifact_hashes(root)
                        staged_last = pending / "last.pt"
                        intact = staged_last.read_bytes()
                        staged_last.write_bytes(b"damaged")
                        with self.assertRaisesRegex(ValueError, "unrecoverable"):
                            train.resume_state(args)
                        self.assertEqual(train.artifact_hashes(root), partial)
                        staged_last.write_bytes(intact)
                        for path in (
                            pending / "commit.json",
                            pending / "last.pt",
                            root / "best.pt",
                        ):
                            alias = self.work / "linked"
                            alias.hardlink_to(path)
                            with self.assertRaisesRegex(ValueError, "linked"):
                                train.resume_state(args)
                            alias.unlink()
                state, hashes = train.resume_state(args)
                self.assertEqual(hashes, expected)
                self.assertEqual(state["epoch"], 1 if staging else 2)
                self.assertFalse((root / train.PENDING).exists())
                train.train(args)
                self.assertEqual(train.load_checkpoint(args.resume)["epoch"], 3)
                self.assertEqual(sentinel.read_bytes(), b"unrelated")

    def test_pending_successor_and_fallback(self):
        import torch

        from . import train

        torch.set_num_threads(2)
        args = self.mixed_args()
        args.epochs = 7
        args.patience = 10
        template = args.out_dir
        publish = train.publish_generation

        def interrupt(root, state, best, previous):
            if state["epoch"] != 6:
                return publish(root, state, best, previous)
            old = train.load_checkpoint(root / "last.pt")
            with patch.object(train, "replace_artifact", side_effect=OSError("before replace")):
                publish(root, state, old["best"], previous)

        with (
            patch.object(train, "publish_generation", interrupt),
            self.assertRaisesRegex(OSError, "before replace"),
        ):
            train.train(args)
        before = train.artifact_hashes(template)
        self.assertFalse((template / train.PENDING / "best.pt").exists())

        def fixture(name):
            root = shutil.copytree(template, self.work / ("fixture-" + name))
            args.out_dir, args.resume = root, root / "last.pt"
            return root, root / train.PENDING

        for case in ("rollback", "skip", "config", "history", "run", "predecessor"):
            with self.subTest(case=case):
                root, pending = fixture(case)
                marker = read_json(pending / "commit.json")
                self.assertEqual(marker["previous"], before)
                state = train.load_checkpoint(pending / "last.pt")
                if case == "rollback":
                    state["epoch"], state["history"] = 3, state["history"][:3]
                elif case == "skip":
                    state["epoch"] = 7
                    state["history"].append({**state["history"][-1], "epoch": 7})
                elif case == "config":
                    state["config"]["patience"] += 1
                elif case == "history":
                    state["history"][4]["train_loss"] += 1.0
                elif case == "run":
                    state["run_id"] = "0" * 32
                else:
                    marker["predecessor"]["last_sha256"] = "0" * 64
                torch.save(state, pending / "last.pt")
                write_json(pending / "history.json", state["history"])
                write_json(
                    pending / "run_config.json",
                    {**state["config"], "best_sha256": state["best_sha256"]},
                )
                for name in ("last.pt", "history.json", "run_config.json"):
                    marker["updated"][name] = sha256(pending / name)
                write_json(pending / "commit.json", marker)
                with self.assertRaisesRegex(ValueError, "successor|generation"):
                    train.resume_state(args)
                self.assertEqual(train.artifact_hashes(root), before)
                self.assertTrue(pending.exists())

        for case in ("missing", "corrupt", "both"):
            with self.subTest(case=case):
                root, pending = fixture(case)
                if case == "missing":
                    (pending / "last.pt").unlink()
                else:
                    (pending / "last.pt").write_bytes(b"damaged")
                evidence = {p.name: p.read_bytes() for p in pending.iterdir()}
                if case == "both":
                    (root / "history.json").write_bytes(b"damaged")
                    damaged = train.artifact_hashes(root)
                    with self.assertRaisesRegex(ValueError, "unrecoverable"):
                        train.resume_state(args)
                    self.assertEqual(train.artifact_hashes(root), damaged)
                    self.assertTrue(pending.exists())
                else:
                    state, hashes = train.resume_state(args)
                    self.assertEqual((state["epoch"], hashes), (5, before))
                    self.assertEqual(train.artifact_hashes(root), before)
                    self.assertFalse(pending.exists())
                    (saved,) = root.glob(".quarantine-*")
                    self.assertEqual({p.name: p.read_bytes() for p in saved.iterdir()}, evidence)
                    self.assertEqual(train.resume_state(args)[1], before)

        replace = train.replace_artifact
        for case in ("destination", "identity", "staging", "after"):
            with self.subTest(case=case):
                root, pending = fixture(case)
                path = (pending if case == "staging" else root) / "history.json"

                substitute = path.read_bytes() if case == "identity" else b"substitute"

                def inject(
                    directory,
                    name,
                    source,
                    destination,
                    case=case,
                    path=path,
                    substitute=substitute,
                ):
                    if name == "history.json" and case != "after":
                        temp = directory / "substitute"
                        temp.write_bytes(substitute)
                        temp.replace(path)
                    replace(directory, name, source, destination)
                    if name == "last.pt" and case == "after":
                        path.write_bytes(b"substitute")

                with (
                    patch.object(train, "replace_artifact", inject),
                    self.assertRaisesRegex(ValueError, "replacement|published generation"),
                ):
                    train.resume_state(args)
                self.assertEqual(path.read_bytes(), substitute)
                self.assertTrue(pending.exists())

        root, pending = fixture("unchanged-best")
        with train.run_lock(root), self.assertRaisesRegex(ValueError, "locked"):
            train.resume_state(args)
        self.assertEqual(train.artifact_hashes(root), before)
        state, hashes = train.resume_state(args)
        self.assertEqual(state["epoch"], 6)
        self.assertEqual(hashes["best.pt"], before["best.pt"])
        self.assertFalse(pending.exists())
        train.train(args)
        self.assertEqual(train.load_checkpoint(args.resume)["epoch"], 7)

    def test_checkpoint_snapshot(self):
        from io import BytesIO

        import torch

        from . import train
        from .evaluate import evaluate

        torch.set_num_threads(2)
        args = self.mixed_args()
        args.epochs = 1
        train.train(args)
        source = args.out_dir / "best.pt"
        linked = self.work / "linked.pt"
        linked.hardlink_to(source)
        with self.assertRaisesRegex(ValueError, "hard-linked"):
            train.checkpoint_snapshot(linked)
        linked.unlink()
        original_load = torch.load

        def exercise(path, action):
            original = path.read_bytes()
            expected = sha256(path)
            swapped = False

            def swap(stream, **kwargs):
                nonlocal swapped
                self.assertIsInstance(stream, BytesIO)
                if stream.getvalue() == original:
                    self.assertFalse(swapped)
                    replacement = self.work / "replacement"
                    replacement.write_bytes(b"replacement")
                    replacement.replace(path)
                    swapped = True
                return original_load(stream, **kwargs)

            with patch.object(torch, "load", swap):
                actual = action()
            self.assertTrue(swapped)
            self.assertEqual(actual, expected)
            self.assertNotEqual(sha256(path), expected)

        child = self.work / "child"
        args.init_from = shutil.copyfile(source, self.work / "init.pt")

        def initialize():
            with patch.object(args, "out_dir", child):
                train.train(args)
            return read_json(child / "run_config.json")["init_from_checkpoint_sha256"]

        exercise(args.init_from, initialize)
        options = SimpleNamespace(
            splits=args.splits,
            root=args.root,
            training_splits=None,
            extra_splits=args.extra_splits,
            extra_root=args.extra_root,
            checkpoint=shutil.copyfile(source, self.work / "eval.pt"),
            calibration=None,
            split="val",
            out_dir=self.work / "eval",
        )

        def validate():
            evaluate(options)
            return read_json(options.out_dir / "eval_val.json")["checkpoint_sha256"]

        exercise(options.checkpoint, validate)
        args.init_from = None
        args.resume = args.out_dir / "last.pt"
        exercise(args.resume, lambda: train.resume_state(args)[1]["last.pt"])

    def test_mixed_evaluation_inventory(self):
        import torch

        from .evaluate import evaluate
        from .train import load_checkpoint, train, verify_ancestry

        args = self.mixed_args()
        args.epochs = 1
        with (
            patch.object(args, "extra_splits", args.splits),
            patch.object(args, "extra_root", args.root),
            self.assertRaisesRegex(ValueError, "extra dataset overlaps"),
        ):
            train(args)
        self.assertFalse(args.out_dir.exists())
        train(args)
        args.init_from = args.out_dir / "best.pt"
        args.out_dir = self.work / "child"
        with (
            patch.object(args, "extra_splits", None),
            patch.object(args, "extra_root", None),
            patch.object(args, "epoch_samples", None),
            self.assertRaisesRegex(ValueError, "inherited extra inventory"),
        ):
            train(args)
        self.assertFalse(args.out_dir.exists())
        parent = load_checkpoint(args.init_from)
        for key in ("train_val_sha256", "extra_train_val_sha256", "extra_splits_sha256"):
            changed = deepcopy(parent)
            changed["config"][key] = "0" * 64
            other = self.work / "different.pt"
            torch.save(changed, other)
            with (
                patch.object(args, "init_from", other),
                self.assertRaisesRegex(ValueError, "inventory"),
            ):
                train(args)
            self.assertFalse(args.out_dir.exists())
        train(args)
        args.init_from = args.out_dir / "last.pt"
        args.out_dir = self.work / "grandchild"
        train(args)
        config = read_json(args.out_dir / "run_config.json")
        self.assertEqual(len(config["inherited_inventories"]), 2)
        for record in config["inherited_inventories"]:
            self.assertEqual(record["extra_train_val_sha256"], config["extra_train_val_sha256"])
        options = SimpleNamespace(
            splits=args.splits,
            root=args.root,
            training_splits=None,
            checkpoint=args.out_dir / "best.pt",
            calibration=None,
            split="val",
            out_dir=self.work / "eval",
        )
        with self.assertRaisesRegex(ValueError, "requires --extra-splits"):
            evaluate(options)
        options.extra_splits = args.splits
        options.extra_root = args.root
        with self.assertRaisesRegex(ValueError, "extra inventory differs"):
            evaluate(options)
        options.extra_splits = args.extra_splits
        options.extra_root = args.extra_root
        original = load_checkpoint(options.checkpoint)
        for ancestor in original["config"]["inherited_inventories"]:
            with self.assertRaisesRegex(ValueError, "checkpoint chain"):
                verify_ancestry(original["config"], ancestor["checkpoint_sha256"])
        rejected = self.work / "rejected"
        for case in ("mismatch", "dropped", "cycle", "null", "removed"):
            with self.subTest(case=case):
                changed = deepcopy(original)
                cfg = changed["config"]
                first, second = cfg["inherited_inventories"]
                keys = ("extra_dataset", "extra_train_val_sha256", "extra_splits_sha256")
                if case == "mismatch":
                    first["extra_train_val_sha256"] = "f" * 64
                elif case == "dropped":
                    second.update(dict.fromkeys(keys))
                elif case == "cycle":
                    second["checkpoint_sha256"] = first["checkpoint_sha256"]
                    cfg["init_from_checkpoint_sha256"] = first["checkpoint_sha256"]
                else:
                    cfg.update(
                        inherited_inventories=[],
                        init_from_checkpoint_sha256=None,
                        requested_epoch_samples=65,
                        effective_epoch_samples=66,
                    )
                    for key in keys:
                        if case == "removed":
                            del cfg[key]
                        else:
                            cfg[key] = None
                torch.save(changed, other)
                with (
                    patch.object(args, "out_dir", rejected),
                    patch.object(args, "init_from", other),
                    self.assertRaisesRegex(ValueError, "inventory|checkpoint chain"),
                ):
                    train(args)
                with (
                    patch.object(options, "checkpoint", other),
                    patch.object(
                        options,
                        "extra_splits",
                        args.extra_splits if cfg.get("extra_dataset") else None,
                    ),
                    self.assertRaisesRegex(ValueError, "inventory|checkpoint chain"),
                ):
                    evaluate(options)
                self.assertFalse(rejected.exists())
                self.assertFalse(options.out_dir.exists())
        evaluate(options)
        extra, _ = read_splits(args.extra_splits, args.extra_root)
        self.root = self.work / "external"
        options.root = self.root
        options.split = "test"
        options.training_splits, options.training_root = args.splits, args.root
        options.splits = self.work / "ext/splits.json"
        copied = self.image(self.root / "Apple healthy/renamed.png")
        for part in (*PARTITIONS, "transformed"):
            if part == "transformed":
                source = extra["train"][0]
                copied = copied.rename(copied.with_name(photo_id(source) + "___flip.jpg"))
                with Image.open(args.extra_root / source["path"]) as image:
                    image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(copied)
                self.assertNotEqual(sha256(copied), source["sha256"])
            else:
                shutil.copyfile(args.extra_root / extra[part][0]["path"], copied)
            self.prepare(
                "plantdoc",
                options.splits.parent,
                "--training-splits",
                args.splits,
                "--training-root",
                args.root,
                "--overwrite",
            )
            with self.assertRaisesRegex(ValueError, "external test overlaps"):
                evaluate(options)
            self.assertFalse((options.out_dir / "eval_test.json").exists())
        self.image(copied.rename(copied.with_name("independent.png")))
        self.prepare(
            "plantdoc",
            options.splits.parent,
            "--training-splits",
            args.splits,
            "--training-root",
            args.root,
            "--overwrite",
        )
        evaluate(options)
        self.assertTrue((options.out_dir / "eval_test.json").is_file())

    def test_legacy_single_dataset_evaluation(self):
        import torch

        from .evaluate import evaluate
        from .train import data_fingerprint, train

        args = self.mixed_args()
        splits = read_json(args.splits)
        audit_path = args.splits.with_name("manifest.json")
        audit = read_json(audit_path)
        for part in PARTITIONS:
            for row in splits[part]:
                row["source_photo_id"] = v1_photo_id(row)
                self.assertEqual(
                    row["source_photo_id"], Path(row["path"]).stem.split("___")[-1].lower()
                )
        fingerprint = data_fingerprint(splits)
        write_json(args.splits, splits)
        write_json(audit_path, {**audit, "splits_sha256": sha256(args.splits)})
        mixed = SimpleNamespace(**vars(args))
        args.extra_splits = args.extra_root = args.epoch_samples = None
        args.augment_profile, args.label_smoothing, args.weight_decay = "default", 0.0, 0.01
        args.extra_fraction, args.extra_val_weight = 0.35, 0.5
        args.cosine_lr, args.epochs = False, 1
        train(args)
        args.resume = args.out_dir / "last.pt"
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        config = state["config"]
        self.assertEqual(config["train_val_sha256"], fingerprint)
        for key in (
            "extra_fraction",
            "extra_val_weight",
            "requested_epoch_samples",
            "effective_epoch_samples",
        ):
            self.assertNotIn(key, config)
        for key in (
            "no_pretrained",
            "requested_epochs",
            "requested_device",
            "requested_amp",
            "inherited_inventories",
            "augment_profile",
            "label_smoothing",
            "weight_decay",
            "cosine_lr",
            "init_from_checkpoint_sha256",
            "extra_dataset",
            "extra_train_val_sha256",
            "extra_splits_sha256",
        ):
            del config[key]
        state.pop("scheduler_state")
        torch.save(state, args.resume)
        write_json(args.out_dir / "run_config.json", config)
        options = SimpleNamespace(
            splits=args.splits,
            root=args.root,
            training_splits=None,
            checkpoint=args.resume,
            calibration=None,
            split="val",
            out_dir=self.work / "eval",
        )
        evaluate(options)
        options.split = "test"
        evaluate(options)
        mixed.init_from = args.resume
        mixed.out_dir = self.work / "from-legacy"
        mixed.epochs = 1
        train(mixed)
        chain = read_json(mixed.out_dir / "run_config.json")["inherited_inventories"]
        self.assertEqual(chain[0]["train_val_sha256"], config["train_val_sha256"])
        self.assertIsNone(chain[0]["extra_train_val_sha256"])
        row = splits["train"][0]
        view = {"path": photo_id(row) + "_flip.jpg", "sha256": "0" * 64, "group": "other"}
        with self.assertRaisesRegex(ValueError, "external test overlaps"):
            verify_external([view], splits)
        with self.assertRaisesRegex(ValueError, "extra dataset overlaps"):
            verify_extra(
                {"source": {"enabled": True}, "train": [view], "val": [], "test": []}, splits
            )
        mixed.out_dir, options.out_dir = self.work / "bad-init", self.work / "bad-eval"
        options.split = "val"
        for key, value, reason in (
            ("source_photo_id", photo_id(row), "invalid split row"),
            ("sha256", "0" * 64, "trusted preparation inventory"),
            ("source_label", "wrong", "split counts differ"),
        ):
            changed = deepcopy(splits)
            changed["train"][0][key] = value
            write_json(args.splits, changed)
            write_json(audit_path, {**audit, "splits_sha256": sha256(args.splits)})
            with self.assertRaisesRegex(ValueError, reason):
                train(mixed)
            with self.assertRaisesRegex(ValueError, reason):
                evaluate(options)
            self.assertFalse(mixed.out_dir.exists())
            self.assertFalse(options.out_dir.exists())

    def test_legacy_checkpoint_labels(self):
        import torch

        from .train import load_checkpoint

        config = read_json(REPO / "model/manifest.json")
        lf = (REPO / LABELS_FILE).read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(config["labels_sha256"], labels_sha256(lf))
        config["labels_sha256"] = config.pop("legacy_labels_sha256_crlf")
        self.assertEqual(config["labels_sha256"], LEGACY_CRLF)
        checkpoint, labels = self.work / "legacy.pt", self.work / "labels.json"
        torch.save({"config": config}, checkpoint)
        for content in (lf, lf.replace(b"\n", b"\r\n")):
            labels.write_bytes(content)
            restored = load_checkpoint(checkpoint, labels)["config"]
            self.assertEqual(restored["labels_sha256"], labels_sha256(lf))
            self.assertEqual(restored["legacy_labels_sha256_crlf"], LEGACY_CRLF)
        labels.write_bytes(lf + b" ")
        with self.assertRaisesRegex(ValueError, "legacy labels"):
            load_checkpoint(checkpoint, labels)
        config["active_class_mapping"][0]["condition"] = "changed"
        torch.save({"config": config}, checkpoint)
        with self.assertRaisesRegex(ValueError, "active mapping"):
            load_checkpoint(checkpoint)

    def test_forged_secondary_digest(self):
        import torch

        from .export import export
        from .train import load_checkpoint

        config = read_json(REPO / "model/manifest.json")
        checkpoint = self.work / "forged.pt"
        for key in ("labels_sha256", "labels_sha256_crlf", "legacy_labels_sha256_crlf"):
            torch.save({"config": {**config, key: "0" * 64}}, checkpoint)
            with self.assertRaisesRegex(ValueError, "labels"):
                load_checkpoint(checkpoint)
        config["legacy_labels_sha256_crlf"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "legacy labels"):
            export(SimpleNamespace(checkpoint=checkpoint))
        write_json(self.work / "candidate_manifest.json", config)
        with self.assertRaisesRegex(ValueError, "legacy labels"):
            import_reports(self.work, self.work / "splits.json", self.root)
        self.plant_fixture()
        output = self.work / "audit"
        self.prepare("plantvillage", output)
        path = output / "splits.json"
        audit_path = output / "manifest.json"
        for file in (path, audit_path):
            write_json(file, {**read_json(file), "legacy_labels_sha256_crlf": "0" * 64})
        write_json(audit_path, {**read_json(audit_path), "splits_sha256": sha256(path)})
        with self.assertRaisesRegex(ValueError, "legacy labels"):
            read_splits(path, self.root)

    def test_prepare_rejects_invalid_label_types(self):
        self.plant_fixture()
        path = self.work / "labels.json"
        output = self.work / "audit"
        for field, value, reason in (
            ("class_index", True, "class index"),
            ("class_index", 1.0, "class index"),
            ("release_eligible", 1, "eligibility"),
        ):
            with self.subTest(field=field, value=value):
                labels = read_json(REPO / LABELS_FILE)
                labels["labels"][1][field] = value
                write_json(path, labels)
                error = self.prepare("plantvillage", output, "--labels", path, succeeds=False)
                self.assertIn(reason, error)
                for name in ("splits.json", "manifest.json"):
                    self.assertFalse((output / name).exists())

    def test_conflicting_leaf_ids(self):
        self.plant_fixture()
        path = self.root / "leaf_grouping/leaf-map.json"
        mapping = read_json(path)
        for part, stem, leaf_id in (
            ("train", "original", "first"),
            ("test", "original_flip", "second"),
            ("train", "embedded", "third"),
            ("test", "embedded.jpg_flip", "fourth"),
            ("train", "separate", "branch"),
            ("test", "different", "branch_flip"),
            ("train", "cameraA", "leaf"),
            ("test", "cameraB", "leaf_flip.jpg_1"),
            ("train", "cameraC", "twig"),
            ("test", "cameraD", "twig_flip.jpg_1"),
            ("test", "cameraE", "leaf_flip.jpg_1"),
            ("train", "cameraF", "plant_1"),
            ("test", "cameraG", "plant_2"),
            ("train", "cameraH", "bud"),
            ("test", "cameraI", "bud_flip"),
            ("train", "leaf", "number"),
            ("test", "leaf_1", "other"),
        ):
            label = DISEASE if stem in {"cameraB", "cameraD", "cameraI"} else HEALTHY
            if stem == "cameraE":
                label = "Tomato___healthy"
            name = f"raw/color/{label}/id-{self.sequence}___{stem}.png"
            self.image(self.root / name)
            namespace = "Apple_Frogeye Spot" if stem == "cameraD" else label
            mapping[stem] = [f"{namespace}:::{leaf_id}"]
            with (self.root / f"splits/color_{part}.txt").open("a", encoding="utf-8") as stream:
                stream.write("\n" + name)
        write_json(path, mapping)
        self.prepare("plantvillage", self.work / "audit")
        audit = read_json(self.work / "audit/manifest.json")
        excluded = audit["quarantine"]
        self.assertEqual([r["reason"] for r in excluded], ["conflicting_leaf_ids"] * 14)
        self.assertEqual(len({r["sha256"] for r in excluded}), 14)
        original, _ = read_splits(self.work / "audit/splits.json", self.root)
        self.assertTrue(any("cameraE" in row["path"] for row in original["test"]))
        self.assertTrue(
            any(r["group"].endswith(":::plant_1") for r in original["train"] + original["val"])
        )
        self.assertTrue(any(r["group"].endswith(":::plant_2") for r in original["test"]))
        for index in range(7):
            splits = read_json(self.work / "audit/splits.json")
            changed = deepcopy(audit)
            for row in (excluded[index], excluded[index + 7]):
                part = row["official_split"]
                self.assertNotIn(row["group"], audit["group_partitions"])
                splits[part].append(row)
                changed["group_partitions"][row["group"]] = part
                changed["counts"][part] = splits["counts"][part] = class_counts(splits[part])
            with self.assertRaisesRegex(ValueError, "conflicting mapped leaf|source_photo_id"):
                verify_audit(splits, changed, self.root)

    def test_replay_rejects_partial_official_group(self):
        self.plant_fixture(edge_cases=True)
        output = self.work / "audit"
        self.prepare("plantvillage", output)
        self.check_partial_restore(output, "CrossAlias.JPG")

    def test_replay_rejects_partial_duplicate(self):
        self.plant_fixture(edge_cases=True)
        output = self.work / "audit"
        self.prepare("plantvillage", output)
        self.check_partial_restore(output, "DuplicateA.png", "retained duplicate")
        audit_path = output / "manifest.json"
        audit = read_json(audit_path)
        other = next(row for row in audit["quarantine"] if "DuplicateB.png" in row["path"])
        audit["quarantine"].remove(other)
        write_json(audit_path, audit)
        with self.assertRaisesRegex(ValueError, "incomplete quarantine"):
            read_splits(output / "splits.json", self.root)
        del other["sha256"]
        other["reason"] = "invalid_image_or_path"
        audit["quarantine"].append(other)
        write_json(audit_path, audit)
        self.assert_replay_rejected(output / "splits.json", "preparation inventory")

    def test_numbered_mapping_precedes_fallback(self):
        self.plant_fixture()
        path = self.root / "leaf_grouping/leaf-map.json"
        group = [f"{HEALTHY}:::plant_1"]
        write_json(
            path,
            {**read_json(path), "leaf_1": group, "camera": group, "leaf": [f"{HEALTHY}:::plant_2"]},
        )
        for part, stem in (("train", "leaf_1_flip"), ("test", "camera")):
            name = f"raw/color/{HEALTHY}/{stem}.png"
            self.image(self.root / name)
            with (self.root / f"splits/color_{part}.txt").open("a", encoding="utf-8") as stream:
                stream.write("\n" + name)
        output = self.work / "audit"
        self.prepare("plantvillage", output)
        excluded = read_json(output / "manifest.json")["quarantine"]
        self.assertEqual([r["reason"] for r in excluded], ["cross_official_split_group"] * 2)
        self.assertEqual({r["group"] for r in excluded}, {group[0].casefold()})
        self.check_partial_restore(output, "leaf_1_flip.png")

    def check_partial_restore(self, output, filename, reason="official source inventory"):
        path, audit_path = output / "splits.json", output / "manifest.json"
        splits, audit = read_json(path), read_json(audit_path)
        restored = next(row for row in audit["quarantine"] if filename in row["path"])
        audit["quarantine"].remove(restored)
        del restored["reason"]
        groups = {}
        for row in [*splits["train"], *splits["val"], *splits["test"], restored]:
            groups.setdefault(row["group"], []).append(row)
        assignments = group_partitions(groups, True, splits["val_group_fraction"], splits["seed"])
        audit["group_partitions"] = assignments
        for part in ("train", "val", "test"):
            rows = [
                row for g, records in groups.items() if assignments[g] == part for row in records
            ]
            splits[part] = rows
            audit["counts"][part] = splits["counts"][part] = class_counts(rows)
        write_json(path, splits)
        write_json(audit_path, {**audit, "splits_sha256": sha256(path)})
        self.assert_replay_rejected(path, reason)

    def assert_replay_rejected(self, path, reason):
        from .train import train

        with (
            patch("ml.prepare.image_bytes", side_effect=AssertionError),
            patch("ml.train.image_bytes", side_effect=AssertionError),
        ):
            with self.assertRaisesRegex(ValueError, reason):
                read_splits(path, self.root)
            with self.assertRaisesRegex(ValueError, reason):
                train(SimpleNamespace(splits=path, root=self.root))

    def test_dataset_hard_links(self):
        from .train import Images

        self.plant_fixture()
        outside = self.image(self.work / "outside.png")
        relative = f"raw/color/{HEALTHY}/linked.png"
        (self.root / relative).hardlink_to(outside)
        with (self.root / "splits/color_train.txt").open("a", encoding="utf-8") as stream:
            stream.write("\n" + relative)
        output = self.work / "audit"
        self.prepare("plantvillage", output)
        splits, _ = read_splits(output / "splits.json", self.root)
        excluded = read_json(output / "manifest.json")["quarantine"]
        self.assertEqual(
            [(r["path"], r["reason"]) for r in excluded], [(relative, "invalid_image_or_path")]
        )
        row = splits["train"][0]
        image = self.root / row["path"]
        copy = self.work / "copy.png"
        shutil.copyfile(image, copy)
        image.unlink()
        image.hardlink_to(copy)
        self.assertEqual(sha256(image), row["sha256"])
        with self.assertRaisesRegex(ValueError, "linked"):
            Images(self.root, [row], {row["label"]: 0})[0]

    def test_training_rejects_invalid_audit_before_loading_images(self):
        from .train import train

        self.plant_fixture()
        output = self.work / "audit"
        self.prepare("plantvillage", output)
        path, audit_path = output / "splits.json", output / "manifest.json"
        original, audit = read_json(path), read_json(audit_path)
        args = SimpleNamespace(splits=path, root=self.root)
        audit_path.unlink()
        with self.assertRaises(FileNotFoundError):
            train(args)
        for case in ("official assignment", "overlaps", "replay", "official source"):
            with self.subTest(case=case):
                splits, manifest = deepcopy(original), deepcopy(audit)
                record = splits["test"][0]
                splits["train"].append(record)
                if case != "overlaps":
                    splits["test"].pop(0)
                if case in ("replay", "official source"):
                    record["official_split"] = "train"
                    manifest["group_partitions"][record["group"]] = "train"
                if case == "replay":
                    manifest["seed"] = splits["seed"] = 7
                for part in ("train", "test"):
                    manifest["counts"][part] = splits["counts"][part] = class_counts(splits[part])
                write_json(path, splits)
                write_json(audit_path, {**manifest, "splits_sha256": sha256(path)})
                with self.assertRaisesRegex(ValueError, case):
                    train(args)

        for digest in ("", "z" * 64, "a" * 63, None):
            splits = deepcopy(original)
            if digest is None:
                del splits["test"][0]["sha256"]
            else:
                splits["test"][0]["sha256"] = digest
            write_json(path, splits)
            write_json(audit_path, {**audit, "splits_sha256": sha256(path)})
            with self.assertRaisesRegex(ValueError, "invalid split row"):
                train(args)
        for row in original["test"]:
            del audit["group_partitions"][row["group"]]
        original["test"] = []
        original["counts"]["test"] = audit["counts"]["test"] = {}
        write_json(path, original)
        write_json(audit_path, {**audit, "splits_sha256": sha256(path)})
        with self.assertRaisesRegex(ValueError, "non-empty"):
            train(args)

    def test_test_only_class_before_training(self):
        from .train import train

        self.plant_fixture()
        relative = "raw/color/Tomato___healthy/capture___extra.png"
        self.image(self.root / relative)
        with (self.root / "splits/color_test.txt").open("a", encoding="utf-8") as stream:
            stream.write("\n" + relative)
        output = self.work / "audit"
        self.prepare("plantvillage", output)
        with self.assertRaisesRegex(ValueError, "test contains labels absent"):
            train(SimpleNamespace(splits=output / "splits.json", root=self.root))

    def test_numeric_photo_views(self):
        self.plant_fixture()
        names = ("leaf7.png", "leaf7_1.png", "leaf7_1_2.png")
        with (self.root / "splits/color_train.txt").open("a", encoding="utf-8") as stream:
            for name in names:
                relative = f"raw/color/{HEALTHY}/{name}"
                self.image(self.root / relative)
                stream.write("\n" + relative)
        output = self.work / "audit"
        self.prepare("plantvillage", output)
        splits, _ = read_splits(output / "splits.json", self.root)
        views = [r for r in splits["train"] + splits["val"] if "leaf7" in r["path"]]
        self.assertEqual(len(views), 3)
        self.assertEqual({r["source_photo_id"] for r in views}, {"leaf7"})
        self.assertEqual(len({r["group"] for r in views}), 1)
        for name in names:
            with self.assertRaisesRegex(ValueError, "external test overlaps"):
                verify_external([{"path": name, "group": "other", "sha256": "0" * 64}], splits)
        views[-1]["source_photo_id"] = "leaf7_1_2"
        with self.assertRaisesRegex(ValueError, "invalid split row"):
            verify_audit(splits, read_json(output / "manifest.json"), self.root)

    def test_external_inventory(self):
        self.plant_fixture()
        self.prepare("plantvillage", self.work / "audit")
        path = self.work / "audit/splits.json"
        training, _ = read_splits(path, self.root)
        row = training["train"][0]
        source = self.root / row["path"]
        self.root = self.work / "external"
        copied = self.image(self.root / "Apple healthy/renamed.png")
        shutil.copyfile(source, copied)
        output = self.work / "external-splits"
        args = (
            "plantdoc",
            output,
            "--training-splits",
            path,
            "--training-root",
            self.work / "images",
        )
        self.assertIn("external test overlaps", self.prepare(*args, succeeds=False))
        self.image(copied)
        self.prepare(*args)
        external, _ = read_splits(output / "splits.json", self.root)
        for key in ("group", "sha256"):
            external_row = {**external["test"][0], key: training["val"][0][key]}
            with self.assertRaisesRegex(ValueError, "external test overlaps"):
                verify_external([external_row], training)

    def test_external_relabelled_view_and_protected_audits(self):
        import torch

        from .evaluate import evaluate

        self.plant_fixture()
        training_root = self.root
        train_dir = self.work / "audit"
        self.prepare("plantvillage", train_dir)
        path = train_dir / "splits.json"
        training, _ = read_splits(path, training_root)
        self.root = self.work / "external"
        external_dir = self.work / "external-splits"
        args = (
            "plantdoc",
            external_dir,
            "--training-splits",
            path,
            "--training-root",
            training_root,
        )
        view = self.image(self.root / "Apple healthy/independent.png")
        self.prepare(*args)
        ext_path = external_dir / "splits.json"
        ext = read_json(ext_path)
        row = ext["test"][0]
        self.assertEqual(row["source_photo_id"], "independent")
        source = next(r for r in training["val"] if r["label"] == DISEASE)
        for name in ("leaf.png", "leaf.jpg_flip.png", "leaf_1.png", "leaf_flip.jpg_1.png"):
            self.assertEqual(photo_id({"path": name}), "leaf")
        view = view.rename(view.with_name(source["source_photo_id"] + "_flip.jpg_1.png"))
        self.assertNotEqual(sha256(view), source["sha256"])
        self.assertIn("external test overlaps", self.prepare(*args, "--overwrite", succeeds=False))

        # Replay an otherwise consistent external audit with the conflicting view.
        registry = read_json(REGISTRY)
        registry["plantdoc"]["enabled"] = True
        registry_file = self.work / "registry.json"
        write_json(registry_file, registry)
        audit_path = external_dir / "manifest.json"
        audit = read_json(audit_path)
        ext["source"] = audit["source"] = registry["plantdoc"]
        row["path"] = view.relative_to(self.root).as_posix()
        row["source_photo_id"] = source["source_photo_id"]
        row["group"] = "apple healthy:::folder:::" + row["source_photo_id"]
        audit["group_partitions"] = {row["group"]: "test"}
        write_json(ext_path, ext)
        write_json(audit_path, {**audit, "splits_sha256": sha256(ext_path)})
        checkpoint = self.work / "fixture.pt"
        torch.save({"config": read_json(REPO / "model/manifest.json")}, checkpoint)
        options = SimpleNamespace(
            root=self.root,
            training_root=training_root,
            splits=ext_path,
            training_splits=path,
            calibration=None,
            checkpoint=checkpoint,
            split="test",
            out_dir=self.work,
        )
        with patch("ml.prepare.REGISTRY", registry_file):
            with self.assertRaisesRegex(ValueError, "external test overlaps"):
                evaluate(options)
            for protected in (path, path.with_name("manifest.json"), ext_path, audit_path):
                options.calibration = protected
                before = protected.read_bytes()
                with self.assertRaisesRegex(ValueError, "distinct paths"):
                    evaluate(options)
                self.assertEqual(protected.read_bytes(), before)
        options.root, options.splits, options.split = training_root, path, "val"
        options.training_splits = None
        trusted = [
            training_root / "splits/color_train.txt",
            training_root / "splits/color_test.txt",
            training_root / "leaf_grouping/leaf-map.json",
            training_root / INVENTORY_FILES[False],
        ]
        for protected in (path, path.with_name("manifest.json"), *trusted):
            options.calibration = protected
            before = protected.read_bytes()
            with self.assertRaisesRegex(ValueError, "distinct paths"):
                evaluate(options)
            self.assertEqual(protected.read_bytes(), before)
        alias = self.work / "alias.json"
        alias.hardlink_to(trusted[0])
        options.calibration = alias
        before = alias.read_bytes()
        with self.assertRaisesRegex(ValueError, "linked"):
            evaluate(options)
        self.assertEqual(alias.read_bytes(), before)

    def test_evaluation_protects_taxonomy_files(self):
        import torch

        from .evaluate import evaluate

        self.plant_fixture()
        output = self.work / "audit"
        self.prepare("plantvillage", output)
        checkpoint = self.work / "fixture.pt"
        torch.save({"config": read_json(REPO / "model/manifest.json")}, checkpoint)
        options = SimpleNamespace(
            checkpoint=checkpoint,
            root=self.root,
            splits=output / "splits.json",
            training_splits=None,
            split="val",
            out_dir=self.work,
        )
        labels, registry = self.work / LABELS_FILE, self.work / "datasets.json"
        labels.parent.mkdir(parents=True)
        shutil.copyfile(REPO / LABELS_FILE, labels)
        shutil.copyfile(REGISTRY, registry)
        with (
            patch("ml.evaluate.REPO", self.work),
            patch("ml.evaluate.REGISTRY", registry),
            patch("ml.evaluate.collect_logits") as inference,
        ):
            for protected in (labels, registry):
                before = protected.read_bytes()
                alias = self.work / ("alias-" + protected.name)
                for destination in (protected, alias):
                    if destination == alias:
                        alias.hardlink_to(protected)
                    options.calibration = destination
                    with self.assertRaisesRegex(ValueError, "distinct paths"):
                        evaluate(options)
                    self.assertEqual(protected.read_bytes(), before)
            options.calibration = None
            unrelated = self.work / "unrelated.json"
            unrelated.write_bytes(b"unchanged")
            (self.work / "eval_val.json").hardlink_to(unrelated)
            with self.assertRaisesRegex(ValueError, "distinct paths"):
                evaluate(options)
            self.assertEqual(unrelated.read_bytes(), b"unchanged")
            inference.assert_not_called()

    def test_isolated_suite_wiring(self):
        local = (REPO / "scripts/check.ps1").read_text(encoding="utf-8")
        self.assertIn("Invoke-CheckedCommand (Resolve-Path -LiteralPath $mlPython).Path", local)
        self.assertIn("@('-m', 'ml.check_ml')", local)
        workflow = (REPO / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        self.assertIn("  ml-checks:", workflow)
        self.assertIn(".venv-ml/bin/python -m ml.check_ml", workflow)

    def test_model_card_eof(self):
        card = (REPO / "docs/model-card.md").read_text(encoding="utf-8")
        self.assertEqual(card, card.rstrip() + "\n")
        registry = read_json(REGISTRY)
        for key in ("plantdoc_train", "plantdoc"):
            entry = registry[key]
            self.assertIn(
                f"| `{key}` | `{entry['role']}` | `{entry['upstream_partition']}` |", card
            )
        self.assertIn(f"`{LABELS_FILE}`", card)
        self.assertNotIn("`label_map`", card)

    def test_plantvillage_split_audit(self):
        self.plant_fixture(edge_cases=True)
        related = f"raw/color/{HEALTHY}/DuplicateA_flip.png"
        self.image(self.root / related)
        with (self.root / "splits/color_train.txt").open("a", encoding="utf-8") as stream:
            stream.write("\n" + related)
        strict = self.work / "strict"
        relaxed = self.work / "relaxed"
        self.prepare("plantvillage", strict)
        self.prepare("plantvillage", relaxed, "--allow-minor-jpeg-quirks")
        self.prepare("plantvillage", strict, "--seed", 7, succeeds=False)
        for path, quirk_count in ((strict, 0), (relaxed, 1)):
            splits, digest = read_splits(path / "splits.json", self.root)
            manifest = read_json(path / "manifest.json")
            self.assertEqual(manifest["splits_sha256"], digest)
            verify_isolation(splits)
            kept = splits["train"] + splits["val"] + splits["test"]
            self.assertTrue(all(row["official_split"] == "test" for row in splits["test"]))
            self.assertTrue(
                all(row["official_split"] == "train" for row in splits["train"] + splits["val"])
            )
            self.assertEqual(manifest["jpeg_quirks"], quirk_count)
            self.assertEqual(sum("Quirk" in row["path"] for row in kept), quirk_count)
            self.assertEqual(
                next(row for row in kept if "alias_final" in row["path"])["group"],
                "apple_frogeye spot:::31.0",
            )
            fallback = [row["group"] for row in kept if "RS_GLSp" in row["path"]]
            self.assertEqual(len(fallback), 2)
            self.assertEqual(len(set(fallback)), 1)
            reasons = [row["reason"] for row in manifest["quarantine"]]
            self.assertEqual(reasons.count("cross_official_split_group"), 4)
            self.assertEqual(reasons.count("duplicate_sha256"), 3)
            self.assertEqual(reasons.count("invalid_official_path"), 1)
            self.assertEqual(reasons.count("invalid_image_or_path"), 3 - quirk_count)
        self.check_partial_restore(relaxed, "DuplicateA_flip.png", "retained duplicate group")
        (self.root / INVENTORY_FILES[False]).unlink()
        self.assert_replay_rejected(strict / "splits.json", "missing trusted preparation inventory")
        self.prepare("plantvillage", strict, "--overwrite")
        self.assertEqual(read_json(strict / "manifest.json")["jpeg_quirks"], 0)
        with (strict / "splits.json").open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(ValueError, "does not match"):
            read_splits(strict / "splits.json")

    def test_folder_dataset(self):
        import torch

        from .train import load_checkpoint, rosters

        for folder in ("Anthracnose", "Healthy"):
            for filename in ("alpha.png", "alpha_variant_2.png", "beta.jpg", "gamma.png"):
                self.image(self.root / folder / filename)
        output = self.work / "folder"
        self.prepare("mangoleafbd", output)
        splits, _ = read_splits(output / "splits.json")
        verify_isolation(splits)
        self.assertEqual(
            {splits["labels"][name]["health_category"] for name in splits["labels"]},
            {"disease", "healthy"},
        )
        self.assertIsNone(splits["labels"]["Healthy"]["class_index"])
        config = {
            "dataset": "mangoleafbd",
            "labels_sha256": splits["labels_sha256"],
            "preprocessing": preprocessing(),
            "active_class_mapping": rosters(splits),
        }
        checkpoint = self.work / "local.pt"
        torch.save({"config": config}, checkpoint)
        self.assertEqual(load_checkpoint(checkpoint)["config"], config)
        self.assertTrue(all(splits[name] for name in ("train", "val", "test")))
        self.assertEqual(original_stem("alpha_flip_horizontal_2_3", folder=True), "alpha")
        for part in ("train", "val", "test"):
            self.assertEqual(
                {row["source_label"] for row in splits[part]}, {"Healthy", "Anthracnose"}
            )

    def test_preprocessing_and_abstention(self):
        pixels = preprocess(Image.new("RGB", (400, 100), (255, 0, 0)))
        self.assertEqual(pixels.shape, (1, 3, 224, 224))
        self.assertEqual(pixels.dtype, np.float32)
        contract = preprocessing()
        mean, std = np.array(contract["mean"]), np.array(contract["std"])
        recovered = pixels[0].transpose(1, 2, 0) * std + mean
        np.testing.assert_allclose(recovered[0, 0], np.full(3, 128 / 255), atol=1e-7)
        np.testing.assert_allclose(recovered[112, 0], [1, 0, 0], atol=1e-7)
        self.assertTrue(np.all((recovered >= -1e-7) & (recovered <= 1 + 1e-7)))
        exif = Image.Exif()
        exif[274] = 6
        rotated = Image.new("RGB", (400, 100), (255, 0, 0))
        rotated.info["exif"] = exif.tobytes()
        self.assertNotEqual(float(preprocess(rotated)[0, 0, 0, 112]), float(pixels[0, 0, 0, 112]))

        logits = np.array([[4, 0, 0], [1, 0.9, -5], [0.8, 0.1, 0.1]])
        calibration = {"temperature": 1.0, "confidence_threshold": 0.45, "margin_threshold": 0.2}
        predictions, statuses = classify(logits, calibration)
        np.testing.assert_array_equal(predictions, [0, -1, 0])
        np.testing.assert_array_equal(statuses, ["identified", "uncertain", "identified"])
        calibration["confidence_threshold"] = 0.6
        np.testing.assert_array_equal(classify(logits, calibration)[0], [0, -1, -1])
        labels = [
            {"health_category": category, "crop": "apple"} for category in ("healthy", "disease")
        ]
        report = metrics(np.array([1, 1, 0]), np.array([0, -1, 0]), labels)
        self.assertEqual(report["false_healthy"]["rate"], 0.5)
        self.assertEqual(report["false_healthy"]["labelled_diseased"], 2)
        self.assertEqual(report["coverage"], 2 / 3)
        self.assertEqual(report["error_among_answered"], 0.5)

    def test_export_protects_inputs(self):
        import torch

        from .export import export

        checkpoint = self.work / "best.pt"
        torch.save({"config": read_json(REPO / "model/manifest.json")}, checkpoint)
        splits = self.work / "splits.json"
        audit = self.work / "manifest.json"
        calibration = self.work / "calibration.json"
        for path in (splits, audit, calibration):
            write_json(path, {})
        for output in ("out", "manifest_out"):
            for protected in (checkpoint, calibration, splits, audit):
                with self.subTest(output=output, protected=protected.name):
                    options = SimpleNamespace(
                        checkpoint=checkpoint,
                        calibration=calibration,
                        splits=splits,
                        out=self.work / "leaf.onnx",
                        manifest_out=self.work / "candidate.json",
                    )
                    alias = self.work / f"{output}-{protected.name}"
                    alias.hardlink_to(protected)
                    setattr(options, output, alias)
                    before = protected.read_bytes()
                    # Checkpoint links fail on load, before export inspects its output paths.
                    reason = "hard-linked" if protected == checkpoint else "distinct paths"
                    try:
                        with self.assertRaisesRegex(ValueError, reason):
                            export(options)
                        del options.splits
                        with self.assertRaisesRegex(ValueError, reason):
                            export(options)
                        self.assertEqual(before, protected.read_bytes())
                    finally:
                        alias.unlink()

    def test_existing_manifest_types(self):
        from . import report_import

        verified = read_json(REPO / "model/manifest.json")
        target = self.work / "model/manifest.json"
        target.parent.mkdir()
        with (
            patch.object(report_import, "REPO", self.work),
            patch.object(report_import, "import_reports", return_value=verified),
            patch.object(sys, "argv", ["report_import", "--run", ".", "--splits", "splits.json"]),
        ):
            for field, value in (("smoke", 0), ("opset", 18.0)):
                write_json(target, {**verified, field: value})
                report_import.main()
                self.assertIs(type(read_json(target)[field]), type(verified[field]))

    def check_report_import(self, run, path, fixtures):
        import torch

        from .train import build_model, data_fingerprint, load_checkpoint

        def checked():
            return import_reports(run, path, self.root, fixtures)

        candidate_path = run / "candidate_manifest.json"
        candidate = read_json(candidate_path)
        checkpoint = run / candidate["model"] / "best.pt"
        state = load_checkpoint(checkpoint)
        config = state["config"]
        if config["smoke"]:
            with self.assertRaisesRegex(ValueError, "smoke"):
                checked()
            return
        manifest = checked()
        self.assertEqual(manifest, checked())
        self.check_import_alias(run, path, fixtures, candidate_path)
        self.check_checkpoint_mapping(state, path)
        calibration_path = run / "eval/calibration.json"

        # Rebind every dependent digest so a stale hash cannot mask a broken checkpoint.
        def bind(replacement):
            torch.save(replacement, checkpoint)
            digest = sha256(checkpoint)
            calibration = {
                **candidate["calibration"],
                "checkpoint_sha256": digest,
                "splits_sha256": sha256(path),
            }
            write_json(calibration_path, calibration)
            refs = dict(
                checkpoint_sha256=digest,
                calibration_sha256=sha256(calibration_path),
                smoke=False,
                splits_sha256=calibration["splits_sha256"],
                active_class_mapping=replacement["config"]["active_class_mapping"],
            )
            write_json(candidate_path, {**candidate, **refs, "calibration": calibration})
            for part in ("val", "test"):
                report = run / "eval" / f"eval_{part}.json"
                write_json(report, {**read_json(report), **refs})

        audit_path = path.with_name("manifest.json")
        original, audit = path.read_bytes(), audit_path.read_bytes()
        for field, value, reason in (
            ("class_index", True, "class index"),
            ("class_index", 1.0, "class index"),
            ("release_eligible", 1, "eligibility"),
        ):
            splits, metadata, altered = json.loads(original), json.loads(audit), deepcopy(config)
            for source in (splits, metadata):
                source["labels"][DISEASE][field] = value
            write_json(path, splits)
            write_json(audit_path, {**metadata, "splits_sha256": sha256(path)})
            altered["active_class_mapping"][0][field] = value
            altered["train_val_sha256"] = data_fingerprint(splits)
            bind({**state, "config": altered})
            with self.assertRaisesRegex(ValueError, reason):
                read_splits(path, self.root)
            with self.assertRaisesRegex(ValueError, reason):
                load_checkpoint(checkpoint)
            with self.assertRaisesRegex(ValueError, reason):
                checked()
        path.write_bytes(original)
        audit_path.write_bytes(audit)
        for changes in ({"train_val_sha256": "0" * 64}, {"smoke": True}):
            bind({**state, "config": {**config, **changes}})
            with self.assertRaisesRegex(ValueError, "checkpoint configuration"):
                checked()
        weights = state["model_state"]
        wrong_shape = {**weights, "0.weight": weights["0.weight"][:1]}
        other = build_model("mobilenet_v3_small", len(config["active_class_mapping"]))
        for broken in (
            {"config": config},
            {k: v for k, v in state.items() if k != "model_state"},
            {**state, "model_state": wrong_shape},
            {**state, "model_state": other.state_dict()},
        ):
            bind(broken)
            with self.assertRaisesRegex(ValueError, "checkpoint weights"):
                checked()
        changed = {**weights, "12.bias": weights["12.bias"] + 1}
        bind({**state, "model_state": changed})
        with self.assertRaisesRegex(ValueError, "parity failed"):
            checked()
        bind(state)
        manifest = checked()
        valid = candidate_path.read_bytes()
        for key in (None, "calibration", "parity"):
            altered = json.loads(valid)
            target = altered[key] if key else altered
            target["unexpected"] = "fixture"
            write_json(candidate_path, altered)
            with self.assertRaisesRegex(ValueError, "invalid candidate"):
                checked()
        for key, value in (
            ("status", "released"),
            ("model_version", 1),
            ("model_file", "other.onnx"),
            ("model", "unknown"),
            ("labels_file", "other.json"),
            ("metrics", {}),
            ("download_url", "unexpected"),
            ("dataset", "other"),
            ("smoke", 0),
            ("preprocessing.exif_transpose", 1),
            ("input_name", "pixels"),
            ("output_name", "scores"),
            ("opset", 17),
            ("opset", 18.0),
            ("calibration.temperature", True),
            ("calibration.seed", 42.0),
            ("parity.batches", []),
            ("parity.provider", "other"),
            ("parity.examples", 99),
            ("parity.near_threshold_changes", False),
            ("parity.label_agreement", 0.9),
            ("parity.max_abs_error", 0.3),
            ("parity.batches.0.max_abs_error", 0.3),
            ("parity.batches.0.input", {"unexpected": 1}),
            ("parity.batches.0.label_agreement", 0.9),
            ("parity.batches.0.near_threshold_changes", 1),
            ("parity.batches.0.batch_size", True),
            ("parity.batches.0.unexpected", {}),
            ("active_class_mapping.0.output_index", False),
            ("active_class_mapping.0.output_index", 0.0),
            ("active_class_mapping.0.release_eligible", 1),
        ):
            with self.subTest(field=key, value=value):
                altered = json.loads(valid)
                target = altered
                *parents, field = key.split(".")
                for parent in parents:
                    target = target[int(parent) if parent.isdigit() else parent]
                target[field] = value
                write_json(candidate_path, altered)
                with self.assertRaises(ValueError):
                    checked()
        candidate_path.write_bytes(valid)
        for part in ("val", "test"):
            report_path = run / "eval" / f"eval_{part}.json"
            self.assertEqual(manifest["report_sha256"][part], sha256(report_path))
            original = report_path.read_bytes()
            report = json.loads(original)
            for key in ("checkpoint_sha256", "calibration_sha256", "splits_sha256", "answered"):
                with self.subTest(split=part, field=key):
                    changed = report[key] + 1 if key == "answered" else "0" * 64
                    write_json(report_path, {**report, key: changed})
                    with self.assertRaises(ValueError):
                        checked()
            report_path.write_bytes(original)

    def check_checkpoint_mapping(self, state, path):
        import torch

        from .evaluate import evaluate
        from .export import export
        from .train import load_checkpoint

        checkpoint = self.work / "altered.pt"
        config = deepcopy(state["config"])
        self.assertNotIn("legacy_labels_sha256_crlf", config)
        config["active_class_mapping"][0].update(class_index=None, condition="changed")
        torch.save({**state, "config": config}, checkpoint)
        with self.assertRaisesRegex(ValueError, "class index"):
            load_checkpoint(checkpoint)
        with self.assertRaisesRegex(ValueError, "class index"):
            export(SimpleNamespace(checkpoint=checkpoint))

        config = deepcopy(state["config"])
        mapping = config["active_class_mapping"]
        mapping[0], mapping[1] = mapping[1], mapping[0]
        for index, row in enumerate(mapping):
            row["output_index"] = index
        torch.save({**state, "config": config}, checkpoint)
        options = SimpleNamespace(
            checkpoint=checkpoint,
            splits=path,
            root=self.root,
            training_splits=None,
            calibration=None,
            split="val",
            out_dir=self.work,
        )
        with patch("ml.evaluate.collect_logits") as inference:
            with self.assertRaisesRegex(ValueError, "training roster"):
                evaluate(options)
            inference.assert_not_called()

    def check_import_alias(self, run, path, fixtures, candidate):
        from . import report_import

        before = candidate.read_bytes()
        target = self.work / "model/manifest.json"
        target.parent.mkdir()
        target.hardlink_to(candidate)
        argv = [
            "report_import",
            "--run",
            run,
            "--splits",
            path,
            "--root",
            self.root,
            "--fixtures-dir",
            fixtures,
        ]
        with (
            patch.object(report_import, "REPO", self.work),
            patch.object(sys, "argv", list(map(str, argv))),
            self.assertRaisesRegex(ValueError, "distinct"),
        ):
            report_import.main()
        self.assertEqual(candidate.read_bytes(), before)
        target.unlink()

    def test_synthetic_training_calibration_and_onnx(self):
        from .train import load_checkpoint

        cherry = "Cherry_(including_sour)___"
        disease = "Tomato___Early_blight"
        self.plant_fixture(labels=(DISEASE, HEALTHY, cherry + "healthy", disease))
        for part in ("train", "test"):
            name = f"raw/color/Tomato___healthy/id-{self.sequence}___collision.png"
            self.image(self.root / name)
            with (self.root / f"splits/color_{part}.txt").open("a", encoding="utf-8") as stream:
                stream.write("\n" + name)
        prepared = self.work / "splits"
        self.prepare("plantvillage", prepared)
        dataset = ("--splits", prepared / "splits.json", "--root", self.root)
        splits = read_json(prepared / "splits.json")
        audit = read_json(prepared / "manifest.json")
        self.assertEqual(len(audit["quarantine"]), 2)
        self.assertTrue(splits["labels"][disease]["release_eligible"])
        self.assertEqual(
            audit["training_release_eligible"],
            {
                HEALTHY: True,
                DISEASE: True,
                disease: False,
                cherry + "healthy": False,
            },
        )
        audit["training_release_eligible"][disease] = True
        with self.assertRaisesRegex(ValueError, "eligibility"):
            verify_audit(splits, audit, self.root)
        train_root = self.work / "train-only"
        for folder in ("splits", "leaf_grouping"):
            shutil.copytree(self.root / folder, train_root / folder)
        for row in splits["train"] + splits["val"]:
            destination = train_root / row["path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.root / row["path"], destination)
        fixtures = self.work / "fixtures"
        self.image(fixtures / "parity.png")
        stub = read_json(REPO / "model/manifest.json")
        self.assertEqual(stub["preprocessing"], preprocessing())
        for model, smoke in (("cnn", False), ("cnn", True), ("mobilenet_v3_small", True)):
            with self.subTest(model=model, smoke=smoke):
                output = self.work / f"{model}-onnx-{smoke}"
                run = output / model
                options = (
                    "--splits",
                    prepared / "splits.json",
                    "--root",
                    train_root,
                    "--model",
                    model,
                    "--out-dir",
                    run,
                    "--device",
                    "cpu",
                    *(("--smoke",) if smoke else ()),
                    "--no-pretrained",
                    "--amp",
                )
                if model == "cnn":
                    self.command("train", *options, "--epochs", 2)
                    result = self.command(
                        "train",
                        *options,
                        "--epochs",
                        3,
                        "--resume",
                        run / "last.pt",
                        succeeds=False,
                    )
                    self.assertIn("configuration", result)
                else:
                    self.command("train", *options, "--freeze-backbone-epochs", 1)
                self.assertEqual(len(read_json(run / "history.json")), 2)
                config = read_json(run / "run_config.json")
                self.assertFalse(config["amp"])
                self.assertEqual(
                    [label["class_index"] for label in config["active_class_mapping"]],
                    [1, 3, 6, 29],
                )
                self.assertTrue((run / "last.pt").is_file())
                best = run / "best.pt"
                evaluation = output / "eval"
                calibration = evaluation / "calibration.json"
                options = (
                    "--checkpoint",
                    best,
                    *dataset,
                    "--out-dir",
                    evaluation,
                    "--calibration",
                    calibration,
                )
                self.command("evaluate", *options, "--split", "test", succeeds=False)
                self.command("evaluate", *options, "--split", "test", "--final", succeeds=False)
                self.command("evaluate", *options, "--split", "val")
                before = calibration.read_bytes()
                fitted = json.loads(before)
                self.assertEqual(
                    (fitted["temperature_fit_groups"], fitted["threshold_selection_groups"]), (2, 2)
                )
                self.command("evaluate", *options, "--split", "test", "--final")
                self.assertEqual(before, calibration.read_bytes())
                self.assertEqual(read_json(evaluation / "eval_test.json")["samples"], 4)
                self.assertEqual(read_json(evaluation / "eval_val.json")["samples"], 4)
                onnx = output / "leaf.onnx"
                candidate = output / "candidate_manifest.json"
                self.command(
                    "export",
                    "--checkpoint",
                    best,
                    "--out",
                    onnx,
                    "--calibration",
                    calibration,
                    "--manifest-out",
                    candidate,
                    "--fixtures-dir",
                    fixtures,
                )
                self.assertEqual(set(output.iterdir()), {onnx, candidate, run, evaluation})
                manifest = read_json(candidate)
                for config_or_export in (config, load_checkpoint(best)["config"], manifest):
                    self.assertEqual(
                        [r["release_eligible"] for r in config_or_export["active_class_mapping"]],
                        [True, True, False, False],
                    )
                self.check_report_import(output, prepared / "splits.json", fixtures)
                self.assertEqual(manifest["status"], "candidate_pending_field_validation")
                self.assertIsNone(manifest["metrics"])
                self.assertEqual(manifest["sha256"], sha256(onnx))
                self.assertEqual(
                    manifest["labels_sha256"], labels_sha256((REPO / LABELS_FILE).read_bytes())
                )
                self.assertEqual(manifest["preprocessing"], stub["preprocessing"])
                self.assertEqual(manifest["parity"]["label_agreement"], 1.0)
                self.assertLessEqual(manifest["parity"]["max_abs_error"], 1e-4)
                self.assertEqual(
                    [batch["batch_size"] for batch in manifest["parity"]["batches"]], [1, 2, 1]
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)

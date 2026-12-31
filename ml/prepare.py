"""Prepare audited, local-only image partitions."""

import argparse
import hashlib
import json
import random
import re
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from PIL import Image

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "ml"

from .common import (  # noqa: E402
    IMAGE_EXTENSIONS,
    LABELS_FILE,
    REGISTRY,
    REPO,
    active_labels,
    class_counts,
    image_bytes,
    labels_sha256,
    local_file,
    local_root,
    local_taxonomy,
    open_image,
    read_json,
    read_splits,
    reject_link,
    same_json,
    sha256,
    validate_label_types,
    verify_label_digests,
    write_json,
)

# The original T4 inventory predates photo IDs and active eligibility.
T4_SPLITS_SHA256 = "d192673cf51ab4d6132c3b2ff2a27fc341efb0aac2789f1d621fcc5a619f0bde"
CAPTURE = re.compile(
    r"^(?:(?P<uuid>[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})|(?!\d+___)[0-9a-f]{8,64}"
    r"|(?:id|img|dsc|camera)[_-]?\d+)___"
)


def variant_pattern(optional, required):
    return re.compile(
        rf"(?:[_ -](?:flip(?:ped)?(?:{optional}(?:horizontal|vertical|[hv]))?"
        rf"|(?:horizontal|vertical|[hv]){optional}flip"
        rf"|rot(?:ated?|ation)?(?:{optional}\d+(?:{optional}deg)?)?"
        rf"|aug(?:mented)?|copy|(?:0|90|180|270){optional}deg"
        r"|masked|segmented|gr[ae]yscale|color|final|variant|crop|patch|tile|subimage)"
        rf"\d*(?:{required}\d+)*|\s*\(\d+\)|\.(?:jpe?g|png|webp)(?:_\d+)*)$"
    )


V1_VARIANT = variant_pattern("[_ -]?", "[_ -]")
VARIANT = variant_pattern("[_ -]*", "[_ -]+")
PARTITIONS = ("train", "val", "test")
LEAF_MAP = "leaf_grouping/leaf-map.json"
OFFICIAL_SPLITS = {part: f"splits/color_{part}.txt" for part in ("train", "test")}
INVENTORY_FILES = {
    False: "splits/krishimitra-strict.sha256",
    True: "splits/krishimitra-relaxed.sha256",
}
JPEG_VERIFICATION_ERRORS = (OSError, SyntaxError, ValueError)


def capture_parts(stem):
    # Strip views first so a camera original followed by ___flip keeps its ID.
    match = CAPTURE.match(stem)
    if match and "___" in original_stem(stem):
        return stem[: match.end() - 3], stem[match.end() :]
    return "", stem


def map_stem(stem):
    return capture_parts(stem.casefold().replace("_final_masked", ""))[1]


def original_stem(stem, *, folder=False):
    stem = stem.casefold().replace("_final_masked", "").rstrip("_- ")
    while True:
        previous = stem
        stem = VARIANT.sub("", stem).rstrip("_- ")
        if folder:
            camera = re.search(r"(?:^|___)(?:id|img|dsc|camera)_\d+(?=_|$)", stem)
            start = camera.end() if camera else 0
            stem = stem[:start] + re.sub(r"(?:_\d+)+$", "", stem[start:]).rstrip("_- ")
        if previous == stem:
            break
    if not any(character.isalnum() for character in stem):
        raise ValueError("missing leaf stem")
    return stem


def label_token(value):
    return re.sub(r"[\s_]+", " ", value).strip().casefold()


def photo_id(row):
    return original_stem(PurePosixPath(row["path"]).stem, folder=True)


def v1_photo_id(row):
    stem = PurePosixPath(row["path"]).stem.casefold().replace("_final_masked", "").split("___")[-1]
    stem = stem.split("copy", 1)[0].strip().rstrip("_- ")
    while True:
        previous = stem
        stem = V1_VARIANT.sub("", stem).rstrip("_- ")
        stem = re.sub(r"(?:_\d+)+$", "", stem).rstrip("_- ")
        if previous == stem:
            if not any(c.isalnum() for c in stem):
                raise ValueError("invalid split row: missing V1 leaf stem")
            return stem


def resolve_labels(dataset, entry, label_map):
    for label in label_map["labels"]:
        validate_label_types(label)
    canonical = {label["class_index"]: label for label in label_map["labels"]}
    source = entry.get("label_source", dataset)
    labels = {
        label_token(label["source_label"]): label
        for label in canonical.values()
        if label["dataset_source"] == source
    }
    crosswalk = label_map.get("crosswalk", {})
    if source == crosswalk.get("dataset_source"):
        excluded = {label_token(name) for name in crosswalk["exclusions"]}
        for name, index in crosswalk["overlaps"].items():
            token = label_token(name)
            if token not in excluded:
                labels[token] = canonical[index]
    return labels


def plant_rows(root):
    path = local_file(root, LEAF_MAP)
    leaf_map = defaultdict(set)
    for stem, groups in read_json(path).items():
        leaf_map[map_stem(stem)].update(group.strip().casefold() for group in groups)
    for partition, relative_split in OFFICIAL_SPLITS.items():
        split_path = local_file(root, relative_split)
        for relative in split_path.read_text(encoding="utf-8-sig").splitlines():
            if not relative:
                continue
            parts = relative.split("/")
            if len(parts) != 4 or parts[:2] != ["raw", "color"]:
                yield {"path": relative}, None, "invalid_official_path"
                continue
            source, filename = parts[2:]
            stem = map_stem(PurePosixPath(filename).stem)
            try:
                numbered = original_stem(stem)
                original = original_stem(numbered, folder=True)
            except ValueError:
                yield {"path": relative, "source_label": source}, None, "missing_leaf_stem"
                continue
            matches = leaf_map.get(stem) or leaf_map.get(numbered) or leaf_map.get(original, set())
            direct = {group for group in matches if group.split(":::")[0] == source.casefold()}
            crop = source.casefold().split("___")[0]
            aliases = {
                group for group in matches if re.match(rf"^{re.escape(crop)}(?:[_ ]|:::)", group)
            }
            row = {"path": relative, "source_label": source, "official_split": partition}
            if len(direct) == 1:
                (group,) = direct
                grouping = "leaf_map"
            elif not direct and len(aliases) == 1:
                (group,) = aliases
                grouping = "crop_alias"
            elif matches:
                yield row, None, "ambiguous_or_wrong_crop_leaf_map"
                continue
            else:
                group = f"{source}:::fallback:::{original}"
                grouping = "fallback"
            yield row, (group, grouping), None


def plantdoc_layout(root, entry, registry):
    partition = entry["upstream_partition"]
    opposite = "test" if partition == "train" else "train"
    forbidden = {opposite}
    for name, other in registry.items():
        if other.get("upstream_partition") == opposite:
            forbidden.update((name, Path(other["default_root"]).name))
    root = local_root(root)
    if any(part.casefold() in forbidden for part in root.parts) or any(
        child.name.casefold() in forbidden and child.is_dir() for child in root.iterdir()
    ):
        raise ValueError(f"upstream {opposite} folder conflicts with {entry['role']}")
    return root.name.casefold() in {partition, Path(entry["default_root"]).name}


def folder_rows(root, entry):
    role = entry["role"]
    flat = True
    if entry.get("label_source") == "plantdoc":
        flat = plantdoc_layout(root, entry, read_json(REGISTRY))
    for directory in sorted(root.iterdir()):
        try:
            reject_link(directory)
        except ValueError:
            yield {"path": directory.name}, None, "linked_path"
            continue
        if not directory.is_dir():
            continue
        if directory.name.casefold() in {"train", "test"}:
            folders = sorted(directory.iterdir())
        else:
            if role == "train_expansion" and not flat:
                raise ValueError("flat PlantDoc expansion requires a train or plantdoc_train root")
            folders = [directory]
        for folder in folders:
            try:
                reject_link(folder)
            except ValueError:
                yield {"path": folder.relative_to(root).as_posix()}, None, "linked_path"
                continue
            if not folder.is_dir():
                continue
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                row = {
                    "path": path.relative_to(root).as_posix(),
                    "source_label": folder.name,
                    "official_split": "test" if role == "external_test" else None,
                }
                try:
                    original = original_stem(path.stem, folder=True)
                except ValueError:
                    yield row, None, "missing_leaf_stem"
                    continue
                yield row, (f"{label_token(folder.name)}:::folder:::{original}", "folder"), None


def validate_image(data, allow_quirks):
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with open_image(data) as image:
            jpeg = image.format == "JPEG"
            try:
                image.verify()
                if jpeg and not data.endswith(b"\xff\xd9"):
                    raise ValueError("JPEG end-of-image marker must terminate the file")
                with open_image(data) as decoded:
                    decoded.load()
            except JPEG_VERIFICATION_ERRORS:
                if not (jpeg and allow_quirks):
                    raise
                with open_image(data) as decoded:
                    decoded.convert("RGB").load()
                return True
    return False


def group_partitions(groups, official, fraction, seed):
    rng = random.Random(seed)
    by_class = defaultdict(list)
    assignments = {}
    for group, records in sorted(groups.items()):
        if records[0]["official_split"] == "test":
            assignments[group] = "test"
        else:
            by_class[records[0]["label"]].append(group)
    for _, items in sorted(by_class.items()):
        rng.shuffle(items)
        count = len(items)
        if official:
            validation = min(count - 1, max(1, int(count * fraction + 0.5))) if count > 1 else 0
            test = 0
        else:
            holdout = min(count - 1, max(2, int(count * 0.30 + 0.5))) if count >= 3 else count - 1
            validation, test = (holdout + 1) // 2, holdout // 2
        for split, selection in zip(
            ("val", "test", "train"),
            (items[:validation], items[validation : validation + test], items[validation + test :]),
            strict=True,
        ):
            assignments.update(dict.fromkeys(selection, split))
    if not official:
        # A folder dataset can reuse a photo ID in multiple label folders.
        shared = {}
        for group in sorted(groups):
            photo = groups[group][0]["source_photo_id"]
            assignments[group] = shared.setdefault(photo, assignments[group])
    return assignments


def photo_keys(row, original):
    yield "photo", original
    capture = CAPTURE.match(PurePosixPath(row["path"]).stem.casefold())
    if capture and capture["uuid"]:
        yield "capture", capture["uuid"]
        return
    pv_group = row.get("grouping") in {"leaf_map", "crop_alias", "fallback"}
    if not pv_group and not row.get("path", "").startswith("raw/color/"):
        return
    prefix, _ = capture_parts(original)
    if prefix:
        yield "capture", prefix


def conflicting_views(groups):
    originals = defaultdict(set)
    by_variant = defaultdict(set)
    variants = set()
    for group, records in groups.items():
        for row in records:
            photo = photo_id(row)
            for key in photo_keys(row, photo):
                originals[key].add(group)
            # The PV leaf table uses the stem without the capture prefix.
            _, photo = capture_parts(photo)
            crop = row["source_label"].casefold().split("___")[0]
            originals["crop", crop, photo].add(group)
            # Preserve cross-crop evidence for explicitly augmented filenames.
            key = ("photo", photo)
            by_variant[key].add(group)
            if PurePosixPath(row["path"]).stem.casefold().rpartition("___")[2] != photo:
                variants.add(key)
            if row["grouping"] in {"leaf_map", "crop_alias"}:
                namespace, _, identifier = group.rpartition(":::")
                original = original_stem(identifier)
                originals["leaf", namespace.casefold(), original].add(group)
                # Ordinary IDs (often numbers) are reused across conditions.
                crop = row["source_label"].casefold().split("___")[0]
                key = ("variant", crop, original)
                by_variant[key].add(group)
                if identifier.casefold() != original:
                    variants.add(key)
    for key in variants:
        originals[key] = by_variant[key]
    return {group for ids in originals.values() if len(ids) > 1 for group in ids}


def official_conflicts(inventory):
    conflicts = {group: "conflicting_leaf_ids" for group in conflicting_views(inventory)}
    for group, records in inventory.items():
        if len({row["official_split"] for row in records}) > 1:
            conflicts[group] = "cross_official_split_group"
    return conflicts


def verify_isolation(partitions):
    for key in ("group", "sha256", "path", "source_photo_id"):
        previous = set()
        for name in PARTITIONS:
            rows = partitions[name]
            if key == "source_photo_id":
                current = {identity for row in rows for identity in photo_keys(row, photo_id(row))}
            else:
                current = {row[key] for row in rows}
            if key in {"sha256", "path"} and len(current) != len(rows):
                raise ValueError(f"repeated {key} within split")
            if current & previous:
                raise ValueError(f"{key} overlaps across splits")
            previous |= current


def training_eligibility(rows, labels):
    active = active_labels([labels[name] for name in sorted({row["label"] for row in rows})])
    return {label["source_label"]: label["release_eligible"] for label in active}


def check_inventory(root, splits, audit, *, record=False):
    # Pin exclusions beside the trusted lists, independently of both editable output files.
    rows = [
        (row["path"], row["group"], row["sha256"]) for part in PARTITIONS for row in splits[part]
    ]
    rows.extend(
        (row["path"], row.get("group", ""), row.get("sha256", ""), row["reason"])
        for row in audit["quarantine"]
    )
    digest = hashlib.sha256(json.dumps(sorted(rows)).encode()).hexdigest()
    name = INVENTORY_FILES[audit["allow_minor_jpeg_quirks"]]
    if not (root / name).exists():
        if not record:
            raise ValueError("missing trusted preparation inventory")
        with (root / name).open("x", encoding="ascii") as stream:
            stream.write(digest + "\n")
    if local_file(root, name).read_text(encoding="ascii").strip() != digest:
        raise ValueError("split or quarantine differs from trusted preparation inventory")


def verify_official(groups, root, quarantine):
    # Replay against the source snapshot, independent of both generated JSON files.
    accepted = {r["path"]: r for records in groups.values() for r in records}
    remaining = Counter(accepted.keys())
    remaining.update(row["path"] for row in quarantine)
    inventory = defaultdict(list)
    seen = set()
    for source, grouping, reason in plant_rows(local_root(root)):
        if not reason:
            group, method = grouping
            inventory[group].append({**source, "grouping": method})
        path = source["path"]
        remaining[path] -= 1
        if path not in accepted:
            continue
        row = accepted[path]
        if (
            reason
            or path in seen
            or grouping != (row["group"], row["grouping"])
            or any(row[key] != value for key, value in source.items())
        ):
            raise ValueError("official source assignment or leaf map changed")
        seen.add(path)
    if seen != accepted.keys():
        raise ValueError("missing official source assignment")
    if any(remaining.values()):
        raise ValueError("incomplete quarantine for official source inventory")
    if groups.keys() & official_conflicts(inventory).keys():
        raise ValueError("retained group conflicts with official source inventory")


def verify_audit(splits, audit, source_root=None, digest=None):
    legacy = digest == T4_SPLITS_SHA256
    current_ids = True
    required = ("path", "group", "grouping", "sha256", "source_label", "label")
    for part in PARTITIONS:
        for row in splits[part]:
            if (
                any(not isinstance(row.get(k), str) or not row[k].strip() for k in required)
                or "official_split" not in row
                or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
                or (not legacy and not row.get("source_photo_id"))
            ):
                raise ValueError("invalid split row or image digest")
            if not legacy and row["source_photo_id"] != photo_id(row):
                current_ids = False
    # Both formats used schema 1. Require one rule throughout and keep fingerprinted rows intact.
    if not current_ids and not (
        splits["dataset"] == "plantvillage"
        and same_json(splits.get("schema_version"), 1)
        and all(row["source_photo_id"] == v1_photo_id(row) for p in PARTITIONS for row in splits[p])
    ):
        raise ValueError("invalid split row or image digest")
    verify_isolation(splits)
    entry = splits["source"]
    registry = read_json(REGISTRY)
    if entry != registry[splits["dataset"]] or any(
        not same_json(audit.get(key), value)
        for key, value in splits.items()
        if key not in PARTITIONS
    ):
        raise ValueError("split metadata differs from audit or registry")
    plant = entry["layout"] == "plantvillage_hf"
    external = entry.get("role") == "external_test"
    if entry.get("label_source") == "plantdoc":
        if source_root is None:
            raise ValueError("PlantDoc replay requires the source root")
        flat = plantdoc_layout(source_root, entry, registry)
    for label in splits["labels"].values():
        validate_label_types(label, local=local_taxonomy(entry))
    if not external and any(not splits[part] for part in PARTITIONS):
        raise ValueError("training requires non-empty train, validation and test partitions")
    groups = defaultdict(list)
    for part in PARTITIONS:
        rows = splits[part]
        if class_counts(rows) != audit["counts"][part]:
            raise ValueError("split counts differ from audit")
        expected = ("test" if part == "test" else "train") if plant else None
        if external:
            if part != "test" and rows:
                raise ValueError("external pool must be test-only")
            expected = "test"
        for row in rows:
            if row["official_split"] != expected:
                raise ValueError("official assignment changed")
            if audit["group_partitions"].get(row["group"]) != part:
                raise ValueError("group assignment changed")
            groups[row["group"]].append(row)
    if plant and conflicting_views(groups):
        raise ValueError("conflicting mapped leaf IDs")
    if any(len({r["label"] for r in rows}) != 1 for rows in groups.values()):
        raise ValueError("conflicting group labels")
    replay = group_partitions(
        groups, plant or external, splits["val_group_fraction"], splits["seed"]
    )
    if replay != audit["group_partitions"]:
        raise ValueError("split decisions failed deterministic replay")
    quarantine = audit["quarantine"]
    excluded = Counter(row["sha256"] for row in quarantine if "sha256" in row)
    if any(row["sha256"] in excluded for rows in groups.values() for row in rows):
        raise ValueError("retained duplicate hash in quarantine")
    # Preparation quarantines the entire group, including unique views of a duplicate.
    paired = {row["group"] for row in quarantine if excluded[row.get("sha256")] > 1}
    if groups.keys() & paired:
        raise ValueError("retained duplicate group in quarantine")
    if any(
        row["group"] not in paired or not re.fullmatch(r"[0-9a-f]{64}", row.get("sha256", ""))
        for row in quarantine
        if row["reason"] in {"duplicate_sha256", "conflicting_duplicate_label"}
    ):
        raise ValueError("incomplete duplicate quarantine")
    if plant:
        root = source_root or REPO / entry["default_root"]
        verify_official(groups, root, quarantine)
        if not legacy:
            check_inventory(root, splits, audit)
    if not legacy or "training_release_eligible" in audit:
        if not same_json(
            audit.get("training_release_eligible"),
            training_eligibility(splits["train"], splits["labels"]),
        ):
            raise ValueError("active training eligibility differs from audit")
    data = (REPO / LABELS_FILE).read_bytes()
    verify_label_digests(splits, data)
    verify_label_digests(audit, data)
    if not local_taxonomy(entry) or splits["labels_file"] == LABELS_FILE:
        known = resolve_labels(splits["dataset"], entry, json.loads(data))
        for rows in groups.values():
            for row in rows:
                if entry.get("label_source") == "plantdoc":
                    parts = row["path"].split("/")
                    if (
                        len(parts) not in (2, 3)
                        or (len(parts) == 2 and not external and not flat)
                        or (len(parts) == 3 and parts[0].casefold() != entry["upstream_partition"])
                        or parts[-2] != row["source_label"]
                        or row["grouping"] != "folder"
                        or row["group"] != f"{label_token(row['label'])}:::folder:::{photo_id(row)}"
                    ):
                        raise ValueError("split differs from source folder")
                label = splits["labels"][row["label"]]
                if (plant or external or label["class_index"] is not None) and (
                    label != known.get(label_token(row["source_label"]))
                    or label["source_label"] != row["label"]
                ):
                    raise ValueError("split label differs from canonical map")


def verify_disjoint(rows, training, description):
    def identities(row):
        yield "hash", row["sha256"]
        yield "group", row["group"].casefold()
        yield from photo_keys(row, photo_id(row))

    inventory = {key for part in PARTITIONS for row in training[part] for key in identities(row)}
    if any(key in inventory for row in rows for key in identities(row)):
        raise ValueError(f"{description} overlaps another dataset")


def verify_extra(extra, primary):
    if not extra["source"]["enabled"] or extra["source"].get("role") == "external_test":
        raise ValueError("extra training dataset must be enabled with a training role")
    verify_disjoint((row for part in PARTITIONS for row in extra[part]), primary, "extra dataset")


def verify_external(rows, training):
    if training["source"].get("role") == "external_test" or not training["train"]:
        raise ValueError("expected an audited training inventory")
    verify_disjoint(rows, training, "external test")


def one_sided(rows, labels):
    by_crop = defaultdict(set)
    for row in rows:
        label = labels[row["label"]]
        by_crop[label["crop"]].add(label["health_category"])
    return {
        crop: f"{next(iter(categories))}_only"
        for crop, categories in sorted(by_crop.items())
        if len(categories) == 1
    }


def prepare(args, entry):
    root = local_root(args.root)
    label_bytes = args.labels.read_bytes()
    if entry.get("label_source") == "plantdoc":
        expected = labels_sha256((REPO / LABELS_FILE).read_bytes())
        verify_label_digests({"labels_sha256": expected}, label_bytes)
    label_map = json.loads(label_bytes)
    known = resolve_labels(args.dataset, entry, label_map)
    labels = {}
    quarantine = []
    groups, hashes, inventory = defaultdict(list), defaultdict(list), defaultdict(list)
    quirks = 0
    plant = entry["layout"] == "plantvillage_hf"
    role = entry.get("role", "train")
    rows = plant_rows(root) if plant else folder_rows(root, entry)
    for row, grouping, reason in rows:
        if reason:
            quarantine.append({**row, "reason": reason})
            continue
        group, method = grouping
        name = row["source_label"]
        label = known.get(label_token(name))
        if label is None and local_taxonomy(entry):
            healthy = {label_token(folder) for folder in entry["healthy_folders"]}
            label = {
                "class_index": None,
                "source_label": name,
                "dataset_source": args.dataset,
                "crop": entry["crop"],
                "condition": label_token(name).replace(" ", "_"),
                "health_category": "healthy" if label_token(name) in healthy else "disease",
                "release_eligible": False,
            }
        if method == "folder" and label is not None:
            original = group.split(":::folder:::", 1)[1]
            group = f"{label_token(label['source_label'])}:::folder:::{original}"
        row.update(group=group, grouping=method, source_photo_id=photo_id(row))
        if plant:
            inventory[group].append(row)
        try:
            data = image_bytes(local_file(root, row["path"]))
            quirk = validate_image(data, args.allow_minor_jpeg_quirks)
        except (
            OSError,
            SyntaxError,
            ValueError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
        ) as error:
            quarantine.append(
                {**row, "reason": "invalid_image_or_path", "detail": type(error).__name__}
            )
            continue
        quirks += int(quirk)
        row["sha256"] = hashlib.sha256(data).hexdigest()
        hashes[row["sha256"]].append(row)
        groups[group].append(row)
        if label is not None:
            row["label"] = label["source_label"]
            labels[row["label"]] = label

    conflicts = official_conflicts(inventory)
    for copies in hashes.values():
        if len(copies) > 1:
            reason = (
                "conflicting_duplicate_label"
                if len({row.get("label") for row in copies}) > 1
                else "duplicate_sha256"
            )
            for row in copies:
                conflicts.setdefault(row["group"], reason)
    for group, records in list(groups.items()):
        if any("label" not in row for row in records):
            conflicts.setdefault(group, "unknown_label")
        elif len({row["label"] for row in records}) > 1:
            conflicts.setdefault(group, "conflicting_group_labels")
        if group in conflicts:
            quarantine.extend({**row, "reason": conflicts[group]} for row in groups.pop(group))

    assignments = group_partitions(
        groups, plant or role == "external_test", args.val_group_fraction, args.seed
    )
    partitions = {name: [] for name in PARTITIONS}
    for group, records in groups.items():
        partitions[assignments[group]].extend(records)
    for rows in partitions.values():
        rows.sort(key=lambda row: row["path"])
    verify_isolation(partitions)
    if role == "external_test":
        training, training_sha = read_splits(args.training_splits, args.training_root)
        verify_external(partitions["test"], training)
    if not groups:
        raise ValueError("no usable images after validation")
    metadata = {
        "schema_version": 1,
        "dataset": args.dataset,
        "source": entry,
        "seed": args.seed,
        "val_group_fraction": args.val_group_fraction,
        "labels_sha256": labels_sha256(label_bytes),
        "labels_file": LABELS_FILE
        if args.labels.resolve() == REPO / LABELS_FILE
        else args.labels.name,
        "labels": labels,
        "counts": {part: class_counts(rows) for part, rows in partitions.items()},
        "external_pools": {},
    }
    if role == "external_test":
        metadata["training_splits_sha256"] = training_sha
    return {**metadata, **partitions}, {
        **metadata,
        "group_partitions": assignments,
        "training_release_eligible": training_eligibility(partitions["train"], labels),
        "one_sided_crops": {
            "all": one_sided([row for rows in partitions.values() for row in rows], labels),
            **{part: one_sided(rows, labels) for part, rows in partitions.items()},
        },
        "grouping_counts": {
            method: sum(row["grouping"] == method for rows in partitions.values() for row in rows)
            for method in ("leaf_map", "crop_alias", "fallback", "folder")
        },
        "allow_minor_jpeg_quirks": args.allow_minor_jpeg_quirks,
        "jpeg_quirks": quirks,
        "quarantine": quarantine,
    }


def main():
    registry = read_json(REGISTRY)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=registry)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--training-splits", type=Path)
    parser.add_argument("--training-root", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--labels", type=Path, default=REPO / LABELS_FILE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-group-fraction", type=float, default=0.125)
    parser.add_argument("--allow-minor-jpeg-quirks", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    entry = registry[args.dataset]
    if entry.get("role") == "external_test" and not args.training_splits:
        parser.error("external preparation requires --training-splits")
    if entry["layout"] not in {"plantvillage_hf", "folder_labeled"}:
        parser.error("unsupported dataset layout")
    if not 0 < args.val_group_fraction < 1:
        parser.error("--val-group-fraction must be between 0 and 1")
    if args.root is None:
        if "default_root" not in entry:
            parser.error("--root is required for this dataset")
        args.root = REPO / entry["default_root"]
    output = args.out_dir or REPO / "artifacts/splits" / args.dataset
    if output.exists() or output.is_symlink():
        local_root(output)
        if any(output.iterdir()) and not args.overwrite:
            parser.error("output directory is non-empty; use --overwrite to replace split JSON")
    splits, manifest = prepare(args, entry)
    output.mkdir(parents=True, exist_ok=True)
    local_root(output)
    for name in ("splits.json", "manifest.json"):
        path = output / name
        if path.exists() or path.is_symlink():
            if not args.overwrite:
                parser.error("split output already exists")
            reject_link(path)
            if not path.is_file():
                parser.error("split output must be a regular file")
    with TemporaryDirectory(dir=output) as directory:
        staged_splits = Path(directory) / "splits.json"
        staged_manifest = Path(directory) / "manifest.json"
        write_json(staged_splits, splits)
        write_json(staged_manifest, {**manifest, "splits_sha256": sha256(staged_splits)})
        if entry["layout"] == "plantvillage_hf":
            check_inventory(args.root, splits, manifest, record=True)
        staged_splits.replace(output / staged_splits.name)
        staged_manifest.replace(output / staged_manifest.name)
    print(
        f"{args.dataset}: "
        + ", ".join(f"{part}={len(splits[part])}" for part in PARTITIONS)
        + f", quarantined={len(manifest['quarantine'])}, JPEG quirks={manifest['jpeg_quirks']}"
    )


if __name__ == "__main__":
    main()

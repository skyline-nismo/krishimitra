import hashlib
import json
import os
import struct
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import PurePosixPath
from threading import Event
from unittest.mock import patch
from zlib import compress, crc32

import pytest
from PIL import Image

from krishimitra.ml.dataset import (
    CONTRACT,
    build_splits,
    parse_field_photos,
    parse_paddy_doctor,
    parse_plantdoc,
    parse_plantvillage,
    validate_labels,
    verify_no_leakage,
    write_artifacts,
)

HEALTHY = "Apple___healthy"
SCAB = "Apple___Apple_scab"


def photo(root, relative, value, fmt="PNG", **options):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    with Image.new("RGB", (16, 12), (value, 30, 50)) as image:
        image.save(path, format=fmt, **options)
    return path


def test_contract():
    labels = CONTRACT["labels"]
    validate_labels(labels)
    assert [r["class_index"] for r in labels] == list(range(48))
    assert Counter(r["dataset_source"] for r in labels) == {"plantvillage": 38, "paddy_doctor": 10}
    assert all(
        not r["release_eligible"]
        for r in labels
        if r["crop"] in {"rice", "blueberry", "orange", "raspberry", "soybean", "squash"}
    )
    with pytest.raises(ValueError, match="order"):
        validate_labels(labels[::-1])
    with pytest.raises(ValueError, match="order"):
        validate_labels([dict(labels[0], class_index=1), *labels[1:]])
    with pytest.raises(ValueError, match="Rice"):
        validate_labels([*labels[:-1], dict(labels[-1], release_eligible=True)])


def test_variants_and_official_test(tmp_path):
    variants = [
        "flip",
        "rot",
        "aug",
        "copy",
        "0deg",
        "90deg",
        "180deg",
        "270deg",
        "masked",
        "segmented",
        "grayscale",
        "1",
        "aug_3_flip_rot90",
        "copy2",
        "final_masked",
    ]
    for i, suffix in enumerate(variants):
        photo(tmp_path, f"train/color/{HEALTHY}/leafA_{suffix}.png", i)
    for i, view in enumerate(("color", "grayscale", "segmented")):
        photo(tmp_path, f"train/{view}/{HEALTHY}/leafA.png", i + 20)
    for i in range(7):
        photo(tmp_path, f"train/color/{HEALTHY}/apple{i}.png", i + 30)
    for i in range(2):
        photo(tmp_path, f"test/color/{HEALTHY}/official{i}.png", i + 40)
    records = parse_plantvillage(tmp_path)
    assert Counter(r["leaf_id"] for r in records)["leafa"] == len(variants) + 3
    result = build_splits(records)
    verify_no_leakage(**result)
    splits = result["splits"]
    assert [len({r["leaf_id"] for r in splits[k]}) for k in ("train", "val", "test")] == [7, 1, 2]
    assert splits["test"] == [r for r in records if r["official_partition"] == "test"]
    photo(tmp_path, f"test/color/{HEALTHY}/leafA_copy.png", 60)
    with pytest.raises(ValueError, match="Official test"):
        build_splits(parse_plantvillage(tmp_path))


@pytest.fixture
def village(tmp_path):
    root = tmp_path / "pv"
    for i, label in enumerate((HEALTHY, SCAB)):
        for j in range(20):
            photo(root, f"{label}/fruit{i}-{j}.png", i * 20 + j)
    return parse_plantvillage(root)


def test_stratified_groups_and_seed(village):
    result = build_splits(village, seed=7)
    assert result == build_splits(reversed(village), seed=7)
    assert result != build_splits(village, seed=8)
    assert result["splits"] != build_splits(village, seed=8)["splits"]
    for name, n in (("train", 14), ("val", 3), ("test", 3)):
        assert Counter(r["source_label"] for r in result["splits"][name]) == {HEALTHY: n, SCAB: n}
        assert result["manifest"]["partitions"][name]["one_sided_crops"] == {}
    verify_no_leakage(**result)


@pytest.mark.parametrize(("count", "sizes"), [(1, [1, 0, 0]), (3, [1, 1, 1]), (10, [7, 2, 1])])
def test_small_strata(village, count, sizes):
    result = build_splits(village[:count])
    assert [len(rows) for rows in result["splits"].values()] == sizes
    verify_no_leakage(result["splits"], manifest=result["manifest"])


def test_inconsistent_official_leaf(tmp_path):
    photo(tmp_path, f"test/{SCAB}/leafA.png", 1)
    photo(tmp_path, f"test/{HEALTHY}/leafA_flip.png", 2)
    with pytest.raises(ValueError, match="conflicting labels"):
        build_splits(parse_plantvillage(tmp_path))


def test_inconsistent_phone_sessions(tmp_path, village):
    phone = tmp_path / "field"
    photo(phone, f"sessionA/{SCAB}/photo.png", 64)
    photo(phone, f"sessionB/{SCAB}/photo_crop2.png", 65)
    with pytest.raises(ValueError, match="conflicting capture sessions"):
        build_splits(village + parse_field_photos(phone))


def test_session_conflict_before_duplicate_quarantine(tmp_path):
    pv, field = tmp_path / "pv", tmp_path / "field"
    photo(pv, f"{SCAB}/leaf.png", 1)
    photo(field, f"a/{SCAB}/tree.png", 1)
    photo(field, f"b/{SCAB}/tree_crop2.png", 2)
    with pytest.raises(ValueError, match="conflicting capture sessions"):
        build_splits(parse_plantvillage(pv) + parse_field_photos(field))


def test_duplicate_quarantine_follows_photo_and_session(tmp_path):
    pv, doc, field = (tmp_path / name for name in ("pv", "doc", "field"))
    photo(pv, f"{SCAB}/leaf.png", 1)
    photo(pv, f"{SCAB}/unrelated.png", 2)
    photo(doc, "Apple Scab Leaf/tree_crop1.png", 1)
    photo(field, f"a/{SCAB}/tree_crop2.png", 3)
    photo(field, f"a/{SCAB}/other.png", 4)
    photo(doc, "Apple Scab Leaf/other_crop3.png", 5)
    records = parse_plantvillage(pv) + parse_plantdoc(doc) + parse_field_photos(field)
    result = build_splits(reversed(records))
    verify_no_leakage(**result)
    assert [r["leaf_id"] for r in result["manifest"]["records"]] == ["unrelated"]
    assert Counter(r["exclusion_reason"] for r in result["manifest"]["quarantine"]) == {
        "duplicate_sha256": 2,
        "related_duplicate": 3,
    }


@pytest.mark.parametrize(
    "suffix",
    [
        "rot90deg",
        "rot180deg",
        "rot270deg",
        "flip_horizontal",
        "flip_vertical",
        "hflip",
        "vflip",
        "rot90deg_hflip_2",
        "vertical_flip_segmented",
    ],
)
def test_compound_variant_cannot_cross_official_test(tmp_path, suffix):
    photo(tmp_path, f"train/color/{HEALTHY}/leaf.png", 1)
    photo(tmp_path, f"test/segmented/{HEALTHY}/leaf_{suffix}.png", 2)
    with pytest.raises(ValueError, match="Official test"):
        build_splits(parse_plantvillage(tmp_path))


@pytest.mark.parametrize(
    ("filename", "leaf_id"),
    [
        ("second", "leaf_flip"),
        ("second", "leaf_rot90deg"),
        ("leaf_flip_horizontal", "other"),
    ],
)
def test_loader_leaf_evidence_cannot_split_views(tmp_path, filename, leaf_id):
    photo(tmp_path, "train/leaf.png", 1)
    photo(tmp_path, f"test/{filename}.png", 2)
    rows = [
        {"path": "train/leaf.png", "source_label": SCAB, "leaf_id": "leaf"},
        {"path": f"test/{filename}.png", "source_label": SCAB, "leaf_id": leaf_id},
    ]
    with pytest.raises(ValueError, match="Official test|inconsistent leaf"):
        build_splits(parse_plantvillage(tmp_path, rows=rows))


@pytest.mark.parametrize(
    "suffix",
    ["rot_90_deg", "rot90deg_2_3", "flip_horizontal_2_3", "90_deg", "90_deg_2_3", "flip_90_deg"],
)
@pytest.mark.parametrize("mode", ["folder", "different_ids", "variant_id"])
def test_chained_variant_rejected_on_build_and_replay(tmp_path, suffix, mode):
    original = f"train/{SCAB}/leaf.png"
    other = f"test/{SCAB}/other.png"
    variant = f"test/{SCAB}/leaf_{suffix}.png"
    photo(tmp_path, original, 1)
    path = photo(tmp_path, other, 2)
    run = build_splits(parse_plantvillage(tmp_path))
    rows = None
    if mode == "variant_id":
        variant = other
        leaf_id = f"leaf_{suffix}"
    else:
        path.rename(tmp_path / variant)
        leaf_id = "other"
    if mode != "folder":
        rows = [
            {"path": original, "source_label": SCAB, "leaf_id": "leaf"},
            {"path": variant, "source_label": SCAB, "leaf_id": leaf_id},
        ]
    records = parse_plantvillage(tmp_path, rows=rows)
    with pytest.raises(ValueError, match="Official test|inconsistent leaf"):
        build_splits(records)
    # Keep the active split valid so the rejection has to come from manifest replay.
    test = next(r for r in records if r["official_partition"] == "test")
    saved = next(r for r in run["manifest"]["records"] if r["partition"] == "test")
    saved.update(test)
    with pytest.raises(ValueError, match="Official test|inconsistent leaf"):
        verify_no_leakage(**run)


def test_authoritative_numbered_leaves_survive_replay(tmp_path):
    rows = []
    for i, partition in enumerate(("train", "test"), 1):
        for suffix in ("", "_rot_90_deg_2_3"):
            path = f"{partition}/image_{i}{suffix}.png"
            photo(tmp_path, path, len(rows))
            rows.append({"path": path, "source_label": SCAB, "leaf_id": f"plant_{i}{suffix}"})
    run = build_splits(parse_plantvillage(tmp_path, rows=rows))
    verify_no_leakage(**run)
    assert [r["leaf_id"] for r in run["splits"]["train"]] == ["plant_1"] * 2
    assert [r["leaf_id"] for r in run["splits"]["test"]] == ["plant_2"] * 2


@pytest.mark.parametrize("dataset", ["plantdoc", "paddy_doctor", "field", None])
def test_loader_rejects_foreign_provenance(tmp_path, dataset):
    row = {"path": "image.png", "source_label": HEALTHY, "leaf_id": "a", "dataset_source": dataset}
    with pytest.raises(ValueError, match="provenance"):
        parse_plantvillage(tmp_path, rows=[row])


def test_incomplete_official_pool(tmp_path):
    photo(tmp_path, f"test/{SCAB}/a.png", 1)
    photo(tmp_path, f"{SCAB}/b.png", 2)
    records = parse_plantvillage(tmp_path)
    with pytest.raises(ValueError, match="Incomplete official"):
        build_splits(records)
    with pytest.raises(ValueError, match="Incomplete official"):
        verify_no_leakage({"train": [records[0]], "val": [], "test": [records[1]]})


def test_official_training_only_never_creates_test(tmp_path):
    for i in range(8):
        photo(tmp_path, f"train/{HEALTHY}/leaf{i}.png", i)
    result = build_splits(parse_plantvillage(tmp_path))
    verify_no_leakage(**result)
    assert [len(result["splits"][name]) for name in ("train", "val", "test")] == [7, 1, 0]
    assert result["manifest"]["official_test"] is False


def test_verifier_rejects_training_record_in_official_test(tmp_path):
    photo(tmp_path, f"train/{SCAB}/one.png", 1)
    photo(tmp_path, f"test/{SCAB}/two.png", 2)
    result = build_splits(parse_plantvillage(tmp_path))
    splits = result["splits"]
    splits["test"].append(splits["train"].pop())
    with pytest.raises(ValueError, match="Official test"):
        verify_no_leakage(splits)
    with pytest.raises(ValueError, match="Official test"):
        verify_no_leakage(**result)


@pytest.fixture
def bundle(village, tmp_path):
    doc, paddy, phone = (tmp_path / name for name in ("doc", "rice", "phone"))
    for i, label in enumerate(("Apple Scab Leaf", "Apple Scab Leaf", "leaf spot", "Mystery")):
        photo(doc, f"test/{label}/tree_crop_{i}.png", i + 60)
    photo(paddy, "train_images/blast/paddy1.png", 70)
    photo(paddy, "train_images/normal/paddy2.png", 71)
    for i in range(2):
        photo(phone, f"session-a/{HEALTHY}/phone{i}.png", 80 + i)
    return build_splits(
        village + parse_plantdoc(doc) + parse_paddy_doctor(paddy) + parse_field_photos(phone)
    )


def test_independent_pools_and_exclusions(bundle):
    verify_no_leakage(**bundle)
    pools = bundle["external_pools"]
    doc = pools["plantdoc"]
    assert len(doc) == 2
    assert {r["source_photo_id"] for r in doc} == {"tree"}
    assert {r["class_index"] for r in doc} == {0}
    manifest = bundle["manifest"]
    assert {r["source_label"]: r["exclusion_reason"] for r in manifest["quarantine"]} == {
        "leaf spot": "ambiguous_label",
        "Mystery": "unmapped_label",
    }
    report = manifest["datasets"]["plantdoc"]
    assert report["one_sided_crops"] == {"apple": "disease"}
    assert report["by_class"] == {"0": 2} and report["by_crop"] == {"apple": 2}
    rice = pools["paddy_doctor"]
    assert {r["condition"] for r in rice} == {"blast", "healthy"}
    assert all(r["crop"] == "rice" and not r["release_eligible"] for r in rice)
    assert {r["group_id"] for r in pools["field"]} == {"session-a"}
    for rows in bundle["splits"].values():
        assert all(r["dataset_source"] == "plantvillage" for r in rows)
    bundle["splits"]["val"].append(rice[0])
    with pytest.raises(ValueError, match="Wrong dataset"):
        verify_no_leakage(**bundle)


def test_one_sided_by_partition(village):
    sample = [r for r in village if r["source_label"] == SCAB]
    result = build_splits([*sample, village[-1]])
    manifest = result["manifest"]
    assert manifest["datasets"]["plantvillage"]["one_sided_crops"] == {}
    assert manifest["partitions"]["test"]["one_sided_crops"] == {"apple": "disease"}
    assert not any(r["release_eligible"] for r in manifest["records"])
    manifest["partitions"]["test"]["one_sided_crops"].clear()
    with pytest.raises(ValueError, match="mismatch"):
        verify_no_leakage(**result)


def test_exact_duplicates_and_conflicts(tmp_path):
    pv, doc = tmp_path / "pv", tmp_path / "doc"
    a = photo(pv, f"{SCAB}/a.png", 10)
    photo(doc, "Apple Scab Leaf/b.png", 10)
    photo(pv, f"{HEALTHY}/c.png", 20)
    photo(pv, f"{HEALTHY}/d.png", 20)
    photo(pv, f"{HEALTHY}/e.png", 30)
    photo(doc, "Apple Scab Leaf/f.png", 30)
    photo(pv, f"{SCAB}/g.png", 40)
    result = build_splits(parse_plantvillage(pv) + parse_plantdoc(doc))
    verify_no_leakage(**result)
    manifest = result["manifest"]
    assert len(manifest["records"]) == 1
    assert Counter(r["exclusion_reason"] for r in manifest["quarantine"]) == {
        "duplicate_sha256": 4,
        "conflicting_labels": 2,
    }
    hashes = Counter(r["sha256"] for r in manifest["quarantine"])
    assert hashes[hashlib.sha256(a.read_bytes()).hexdigest()] == 2


@pytest.mark.parametrize(
    "kind", ["leaf_id", "sha256", "cross_pool", "photo", "rice", "index", "missing"]
)
def test_injected_leakage_or_contract_tampering(bundle, kind):
    splits = bundle["splits"]
    train, test = splits["train"][0], splits["test"][0]
    pools = bundle["external_pools"]
    if kind == "leaf_id":
        test["leaf_id"] = test["group_id"] = train["leaf_id"]
    elif kind == "sha256":
        test["sha256"] = train["sha256"]
    elif kind == "cross_pool":
        pools["plantdoc"][0]["sha256"] = train["sha256"]
    elif kind == "photo":
        pools["field"][0]["source_photo_id"] = pools["plantdoc"][0]["source_photo_id"]
    elif kind == "rice":
        pools["paddy_doctor"][0]["release_eligible"] = True
    elif kind == "index":
        bundle["manifest"]["contract"]["labels"].reverse()
    else:
        splits["train"].pop()
    with pytest.raises(ValueError):
        verify_no_leakage(**bundle)


def test_write_verified_relative_artifacts(bundle, tmp_path):
    output = tmp_path / "output"
    write_artifacts(output, **bundle)
    with pytest.raises(ValueError):
        write_artifacts(output, **bundle)
    loaded = {}
    for file in ("manifest.json", "splits.json"):
        text = (output / file).read_text(encoding="utf-8")
        assert "\\" not in text and tmp_path.as_posix() not in text
        loaded[file] = json.loads(text)
    manifest = loaded["manifest.json"]
    for r in manifest["records"] + manifest["quarantine"]:
        assert not PurePosixPath(r["path"]).is_absolute()
    data = loaded["splits.json"]
    verify_no_leakage(data["splits"], manifest, data["external_pools"])


@pytest.mark.parametrize("invalid", [None, [], False, ""])
def test_explicit_invalid_pools_rejected_before_write_and_replay(tmp_path, invalid):
    photo(tmp_path, f"{SCAB}/leaf.png", 1)
    run = build_splits(parse_plantvillage(tmp_path))
    run["external_pools"] = invalid
    with pytest.raises(ValueError):
        verify_no_leakage(**json.loads(json.dumps(run)))
    with pytest.raises(ValueError):
        write_artifacts(tmp_path / "output", **run)
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize(
    "path", ["/root/a.jpg", "C:/dir/a.jpg", r"a\b.jpg", "a/../b", "./a", "a//b", ""]
)
def test_bad_paths(village, path):
    village[0]["path"] = path
    with pytest.raises(ValueError):
        build_splits(village)


@pytest.mark.parametrize(
    "parser", [parse_plantvillage, parse_paddy_doctor, parse_plantdoc, parse_field_photos]
)
def test_missing_label_or_group(tmp_path, parser):
    photo(tmp_path, "orphan.png", 22)
    with pytest.raises(ValueError):
        parser(tmp_path)
    for bad in (
        "orphan.png",
        {"path": "orphan.png"},
        {"path": "orphan.png", "source_label": HEALTHY, "leaf_id": "", "source_photo_id": None},
    ):
        with pytest.raises(ValueError):
            parser(tmp_path, rows=[bad])


@pytest.mark.parametrize("loader", [False, True])
def test_hard_link_rejected(tmp_path, loader):
    source = photo(tmp_path, "original.png", 1)
    root = tmp_path / "village"
    (root / SCAB).mkdir(parents=True)
    name = f"{SCAB}/private.png"
    os.link(source, root / name)
    rows = [{"path": name, "source_label": SCAB, "leaf_id": "leaf"}] if loader else None
    with pytest.raises(ValueError, match="^Linked dataset paths are not allowed$"):
        parse_plantvillage(root, rows=rows)


def test_loader_manifest(tmp_path):
    photo(tmp_path, "raw.png", 3)
    row = {
        "path": "raw.png",
        "source_label": SCAB,
        "leaf_id": "Leaf42",
        "official_partition": "test",
    }
    parsed = parse_plantvillage(tmp_path, rows=[row])
    assert parsed[0]["group_id"] == "leaf42"
    assert build_splits(parsed)["splits"]["test"] == parsed
    with pytest.raises(ValueError, match="Unknown"):
        parse_plantvillage(tmp_path, rows=[dict(row, source_label="Apple___unknown")])
    with pytest.raises(ValueError, match="Unknown"):
        parse_paddy_doctor(
            tmp_path,
            rows=[{"path": "raw.png", "source_label": "new_disease", "source_photo_id": "a"}],
        )


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_allowed_formats(tmp_path, fmt):
    photo(tmp_path, f"{SCAB}/ok.jpg", 8, fmt)
    before = Image.MAX_IMAGE_PIXELS
    assert len(parse_plantvillage(tmp_path)) == 1
    assert Image.MAX_IMAGE_PIXELS == before


@pytest.mark.parametrize("fmt", ["broken", "PNG", "WEBP", "MPO", "GIF", "BMP", "oversize"])
def test_invalid_images_private(tmp_path, fmt):
    name = f"{SCAB}/sensitive.png"
    if fmt in {"broken", "oversize"}:
        path = photo(tmp_path, name, 5)
        data = path.read_bytes()
        chunk = b"IHDR" + (5000).to_bytes(4, "big") * 2 + data[24:29]
        large = data[:12] + chunk + crc32(chunk).to_bytes(4, "big") + data[33:]
        path.write_bytes(large if fmt == "oversize" else data[:35])
    elif fmt == "BMP":
        photo(tmp_path, name, 6, fmt)
    else:
        with Image.new("RGB", (16, 12), "red") as frame:
            photo(tmp_path, name, 5, fmt, save_all=True, append_images=[frame])
    with pytest.raises(ValueError) as error:
        parse_plantvillage(tmp_path)
    assert str(tmp_path) not in str(error.value) and "sensitive" not in str(error.value)


def test_webp_limit_before_decoder(tmp_path):
    path = photo(tmp_path, f"{HEALTHY}/big.webp", 6)
    payload = b"\x00" * 4 + (4999).to_bytes(3, "little") * 2
    body = b"WEBPVP8X" + len(payload).to_bytes(4, "little") + payload
    path.write_bytes(b"RIFF" + len(body).to_bytes(4, "little") + body)
    with patch.object(Image, "open") as decoder, pytest.raises(ValueError):
        parse_plantvillage(tmp_path)
    decoder.assert_not_called()


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_corrupt_container_before_decoder(tmp_path, fmt, recwarn):
    path = photo(tmp_path, f"{HEALTHY}/private.jpg", 1, fmt)
    data = path.read_bytes()
    if fmt == "PNG":
        data = data[:33] + data[8:33] + data[33:]  # Second IHDR with a valid checksum.
    elif fmt == "WEBP":
        data = data[:16] + len(data).to_bytes(4, "little") + data[20:]
    else:
        data = data[:-2]  # Missing end-of-image marker.
    path.write_bytes(data)
    with patch.object(Image, "open") as decoder, pytest.raises(ValueError):
        parse_plantvillage(tmp_path)
    decoder.assert_not_called()
    assert not recwarn.list


@pytest.mark.parametrize("extra", [0, 1])
def test_encoded_image_limit(tmp_path, extra):
    path = photo(tmp_path, f"{HEALTHY}/small.png", 1)
    data = path.read_bytes()
    size = 8 * 1024 * 1024 + extra
    padding = bytes(size - len(data) - 12)
    chunk = b"paDd" + padding
    inserted = len(padding).to_bytes(4, "big") + chunk + crc32(chunk).to_bytes(4, "big")
    path.write_bytes(data[:-12] + inserted + data[-12:])
    assert path.stat().st_size == size
    if not extra:
        assert len(parse_plantvillage(tmp_path)) == 1
        return
    with patch.object(Image, "open") as decoder, patch.object(hashlib, "sha256") as digest:
        with pytest.raises(ValueError):
            parse_plantvillage(tmp_path)
        decoder.assert_not_called()
        digest.assert_not_called()


@pytest.mark.parametrize("damage", ["missing_crc", "bad_crc", "corrupt_exif", "bad_header"])
def test_corrupt_metadata_rejected_privately(tmp_path, damage, recwarn, capsys):
    name = f"{SCAB}/private-photo.jpg"
    if damage == "bad_header":
        photo(tmp_path, name, 2, "JPEG", exif=b"Exif\0\0bad")
    elif damage == "corrupt_exif":
        photo(tmp_path, name, 2, "JPEG", exif=b"Exif\0\0II*\0\x08\0\0\0")
    else:
        path = photo(tmp_path, name, 3)
        path.write_bytes(path.read_bytes()[:-4] + (bytes(4) if damage == "bad_crc" else b""))
    with pytest.raises(ValueError) as exc:
        parse_plantvillage(tmp_path)
    assert str(tmp_path) not in str(exc.value) and "private-photo" not in str(exc.value)
    assert not recwarn.list
    assert capsys.readouterr() == ("", "")


def test_valid_jpeg_exif(tmp_path):
    exif = Image.Exif()
    exif[274] = 1
    photo(tmp_path, f"{SCAB}/oriented.jpg", 2, "JPEG", exif=exif)
    assert len(parse_plantvillage(tmp_path)) == 1


def exif_directory(tag, pointer, *, next_ifd=0, order="<"):
    header = b"II" if order == "<" else b"MM"
    return (
        b"Exif\0\0"
        + header
        + struct.pack(order + "HIHHHIII", 42, 8, 1, tag, 4, 1, pointer, next_ifd)
    )


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
@pytest.mark.parametrize("order", ["<", ">"])
@pytest.mark.parametrize("kind", ["gps", "exif", "thumbnail", "interop", "cycle"])
def test_bad_exif_directory_before_decoder(tmp_path, recwarn, capsys, order, kind, fmt):
    if kind == "thumbnail":
        data = exif_directory(256, 16, next_ifd=255, order=order)
    elif kind == "interop":
        data = exif_directory(0x8769, 26, order=order)
        data += exif_directory(0xA005, 255, order=order)[14:]
    else:
        tag = 0x8825 if kind == "gps" else 0x8769
        data = exif_directory(tag, 8 if kind == "cycle" else 255, order=order)
    photo(tmp_path, f"{SCAB}/private.jpg", 2, fmt, exif=data)
    with patch.object(Image, "open") as decoder, pytest.raises(ValueError) as error:
        parse_plantvillage(tmp_path)
    assert str(error.value) == "Unreadable, unsafe or unsupported image"
    decoder.assert_not_called()
    assert not recwarn.list and capsys.readouterr() == ("", "")


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_valid_nested_exif(tmp_path, fmt):
    data = exif_directory(0x8769, 26, next_ifd=44)
    data += exif_directory(0xA005, 50)[14:] + bytes(12)
    path = photo(tmp_path, f"{SCAB}/nested.jpg", 1, fmt, exif=data)
    record = parse_plantvillage(tmp_path)[0]
    assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("progressive", [False, True])
def test_valid_jpeg_scans(tmp_path, progressive):
    path = photo(
        tmp_path,
        f"{SCAB}/leaf.jpg",
        2,
        "JPEG",
        progressive=progressive,
        subsampling=0,
        restart_marker_blocks=1,
    )
    assert b"\xff\xd0" in path.read_bytes()
    assert len(parse_plantvillage(tmp_path)) == 1


@pytest.mark.parametrize("damage", ["empty", "concatenated", "late_exif"])
def test_invalid_jpeg_scans(tmp_path, damage, recwarn):
    path = photo(tmp_path, f"{SCAB}/private.jpg", 2, "JPEG", progressive=damage == "late_exif")
    data = path.read_bytes()
    first = data.index(b"\xff\xda")
    if damage == "empty":
        start = first + 2
        data = data[: start + struct.unpack_from(">H", data, start)[0]] + b"\xff\xd9"
    elif damage == "concatenated":
        data += data
    else:
        second = data.index(b"\xff\xda", first + 2)
        gps = exif_directory(0x8825, 255)
        app1 = b"\xff\xe1" + struct.pack(">H", len(gps) + 2) + gps
        data = data[:second] + app1 + data[second:]
    path.write_bytes(data)
    with patch.object(Image, "open") as decoder, pytest.raises(ValueError) as error:
        parse_plantvillage(tmp_path)
    assert str(error.value) == "Unreadable, unsafe or unsupported image"
    decoder.assert_not_called()
    assert not recwarn.list


def test_unrelated_warning_scope_during_corrupt_jpeg(tmp_path, recwarn, capsys):
    # The description's 16 bytes would start outside the TIFF payload.
    data = b"Exif\0\0II" + struct.pack("<HIHHHIII", 42, 8, 1, 270, 2, 16, 255, 0)
    photo(tmp_path / "bad", f"{SCAB}/private.jpg", 2, "JPEG", exif=data)
    photo(tmp_path / "ok", f"{SCAB}/clean.jpg", 3, "JPEG")
    entered, done = Event(), Event()
    filters = warnings.filters.copy()

    def unrelated():
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            entered.set()
            assert done.wait(5)
            assert not captured

    with ThreadPoolExecutor(1) as pool:
        worker = pool.submit(unrelated)
        try:
            assert entered.wait(5)
            active = warnings.filters.copy()
            decoder = Image.open

            def check_filters(*args, **kwargs):
                assert warnings.filters == active
                return decoder(*args, **kwargs)

            with patch.object(Image, "open", check_filters):
                parse_plantvillage(tmp_path / "ok")
            with pytest.raises(ValueError, match="^Unreadable, unsafe or unsupported image$"):
                parse_plantvillage(tmp_path / "bad")
        finally:
            done.set()
            worker.result(timeout=5)
    assert warnings.filters == filters
    assert not recwarn.list and capsys.readouterr() == ("", "")


def test_concurrent_pillow_warning_isolation(tmp_path, recwarn):
    photo(tmp_path / "ok", f"{HEALTHY}/clean.jpg", 1, "JPEG")
    # The directory fits, but the description points beyond the EXIF block.
    exif = b"Exif\0\0II*\0\x08\0\0\0\x01\0" + bytes.fromhex("0e01 0200 10000000 ff000000 00000000")
    photo(tmp_path / "bad", f"{HEALTHY}/broken.jpg", 2, "JPEG", exif=exif)

    def parse(name):
        try:
            parse_plantvillage(tmp_path / name)
        except ValueError:
            return False
        return True

    filters = warnings.filters.copy()
    with ThreadPoolExecutor(max_workers=4) as executor:
        assert list(executor.map(parse, ["bad", "ok"] * 8)) == [False, True] * 8
    assert not recwarn.list and warnings.filters == filters


def test_duplicate_blocks_related_views(tmp_path):
    pv, doc = tmp_path / "pv", tmp_path / "doc"
    photo(pv, f"{SCAB}/tree.png", 5)
    photo(pv, f"{SCAB}/tree_flip.png", 6)
    photo(doc, "Apple Scab Leaf/plant_crop1.png", 5)
    photo(doc, "Apple Scab Leaf/plant_crop2.png", 7)
    result = build_splits(parse_plantvillage(pv) + parse_plantdoc(doc))
    verify_no_leakage(**result)
    assert result["manifest"]["records"] == []
    assert Counter(r["exclusion_reason"] for r in result["manifest"]["quarantine"]) == {
        "duplicate_sha256": 2,
        "related_duplicate": 2,
    }


def test_official_loader_cannot_reassign_test(tmp_path):
    photo(tmp_path, "test/image.png", 1)
    row = {"path": "test/image.png", "source_label": SCAB, "leaf_id": "A"}
    assert parse_plantvillage(tmp_path, rows=[row])[0]["official_partition"] == "test"
    with pytest.raises(ValueError, match="partition"):
        parse_plantvillage(tmp_path, rows=[dict(row, official_partition="train")])


def test_placeholder_metadata(tmp_path):
    photo(tmp_path, "source.png", 1)
    row = {"path": "source.png", "source_label": "Apple Scab Leaf", "source_photo_id": "unknown"}
    with pytest.raises(ValueError, match="grouping"):
        parse_plantdoc(tmp_path, rows=[row])
    with pytest.raises(ValueError, match="label"):
        parse_plantdoc(tmp_path, rows=[dict(row, source_label="unlabelled")])


@pytest.mark.parametrize(
    ("parser", "key", "label"),
    [
        (parse_plantvillage, "leaf_id", SCAB),
        (parse_plantdoc, "source_photo_id", "Apple Scab Leaf"),
        (parse_paddy_doctor, "source_photo_id", "blast"),
        (parse_field_photos, "source_photo_id", SCAB),
        (parse_field_photos, "session_id", SCAB),
    ],
)
@pytest.mark.parametrize(
    "invalid",
    [
        "unlabeled",
        "Unlabelled",
        "unknown",
        "none",
        "null",
        " NA ",
        "n/a",
        "missing",
        "todo",
        "default",
        "NaN",
        "N.A.N.",
        "unspecified",
        "not available",
        "not_available",
        "not applicable",
        "NOT-APPLICABLE",
        "n.a.",
        "nil",
        "tbd",
        "___",
        "-",
        ".",
        "/",
        "  ",
        "!$%",
    ],
)
def test_placeholder_group_ids(tmp_path, parser, key, label, invalid):
    row = {
        "path": "photo.png",
        "source_label": label,
        "leaf_id": "a",
        "source_photo_id": "a",
        "session_id": "session",
    }
    row[key] = invalid
    with pytest.raises(ValueError, match="grouping"):
        parser(tmp_path, rows=[row])


@pytest.mark.parametrize("value", [False, 0.0])
def test_strict_loader_index(tmp_path, value):
    row = {"path": "a.jpg", "leaf_id": "a", "source_label": SCAB, "class_index": value}
    with pytest.raises(ValueError, match="class_index"):
        parse_plantvillage(tmp_path, rows=[row])


@pytest.mark.parametrize("label", ["leaf spot", "Mystery"])
@pytest.mark.parametrize("value", [False, True, 0.0, 0, 1, "0"])
def test_unresolved_plantdoc_index(tmp_path, label, value):
    photo(tmp_path, "doc.png", 2)
    row = {"path": "doc.png", "source_photo_id": "tree", "source_label": label}
    with pytest.raises(ValueError, match="class_index"):
        parse_plantdoc(tmp_path, rows=[dict(row, class_index=value)])
    assert parse_plantdoc(tmp_path, rows=[dict(row, class_index=None)])[0]["class_index"] is None


@pytest.mark.parametrize("value", [False, 0.0, True, 1.0])
def test_strict_manifest_indices(tmp_path, value):
    photo(tmp_path, f"{SCAB}/example.png", 4)
    result = build_splits(parse_plantvillage(tmp_path))
    contract = result["manifest"]["contract"]
    if value == 0:
        contract["crosswalk"]["overlaps"]["Apple Scab Leaf"] = value
    else:
        contract["labels"][1]["class_index"] = value
    with pytest.raises(ValueError):
        verify_no_leakage(**result)
    with pytest.raises(ValueError):
        write_artifacts(tmp_path / "invalid", **result)
    assert not (tmp_path / "invalid").exists()


def test_manifest_counts_are_type_sensitive(tmp_path):
    photo(tmp_path, f"{SCAB}/example.png", 4)
    result = build_splits(parse_plantvillage(tmp_path))
    result["manifest"]["datasets"]["plantvillage"]["by_crop"]["apple"] = True
    with pytest.raises(ValueError, match="mismatch"):
        verify_no_leakage(**result)


@pytest.mark.parametrize("invalid", [[], {}, 1, True, False, 1.0, "validation"])
def test_malformed_official_partition(tmp_path, invalid):
    row = {
        "path": "test/source.png",
        "source_label": SCAB,
        "leaf_id": "a",
        "official_partition": invalid,
    }
    with pytest.raises(ValueError, match="Invalid official partition"):
        parse_plantvillage(tmp_path, rows=[row])


def test_invalid_animation_header(tmp_path, recwarn):
    path = photo(tmp_path, f"{HEALTHY}/invalid.png", 6)
    data = path.read_bytes()
    chunk = b"acTL" + bytes(8)
    inserted = (8).to_bytes(4, "big") + chunk + crc32(chunk).to_bytes(4, "big")
    path.write_bytes(data[:33] + inserted + data[33:])
    with pytest.raises(ValueError):
        parse_plantvillage(tmp_path)
    assert not recwarn.list


def test_all_source_labels_resolve_to_their_index(tmp_path):
    photo(tmp_path, "source.png", 2)
    for label in CONTRACT["labels"]:
        parser = (
            parse_plantvillage if label["dataset_source"] == "plantvillage" else parse_paddy_doctor
        )
        row = {
            "path": "source.png",
            "source_label": label["source_label"],
            "leaf_id": "sample",
            "source_photo_id": "sample",
        }
        assert parser(tmp_path, rows=[row])[0]["class_index"] == label["class_index"]
    for source, expected in CONTRACT["crosswalk"]["overlaps"].items():
        row = {"path": "source.png", "source_label": source, "source_photo_id": "sample"}
        assert parse_plantdoc(tmp_path, rows=[row])[0]["class_index"] == expected


def _png_chunk(kind, payload):
    return (
        struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc32(kind + payload))
    )


def _reject_before_decode(root, recwarn):
    with (
        patch.object(Image, "open") as decoder,
        patch.object(hashlib, "sha256") as digest,
        pytest.raises(ValueError, match=r"^Unreadable, unsafe or unsupported image\Z"),
    ):
        parse_plantvillage(root)
    decoder.assert_not_called()
    digest.assert_not_called()
    assert not recwarn.list


@pytest.mark.parametrize("layout", ["JPEG", "PNG", "webp_raw", "webp_wrapped"])
@pytest.mark.parametrize("order", ["<", ">"])
@pytest.mark.parametrize(
    "case",
    [
        "offset",
        "length",
        "offset_only",
        "length_only",
        "type",
        "count",
        "zero_offset",
        "zero_length",
        "valid_long",
        "valid_short",
    ],
)
def test_exif_thumbnail_payload(tmp_path, recwarn, layout, order, case):
    thumbnail = BytesIO()
    with Image.new("RGB", (1, 1)) as image:
        image.save(thumbnail, "JPEG")
    payload = thumbnail.getvalue()
    size = len(payload)
    fields = [0x0201, 0x0202]
    if case == "offset_only":
        fields.pop()
    elif case == "length_only":
        fields.pop(0)
    start = 26 + 6 + 12 * len(fields)
    values = {0x0201: start, 0x0202: size}
    if case in ("offset", "zero_offset"):
        values[0x0201] = 65535 if case == "offset" else 0
    if case in ("length", "zero_length"):
        values[0x0202] = size + 1 if case == "length" else 0
    kind = {"type": 2, "valid_short": 3}.get(case, 4)
    entries = b"".join(
        struct.pack(order + "HHI", tag, kind, 2 if case == "count" else 1)
        + (
            struct.pack(order + "H", values[tag]) + bytes(2)
            if kind == 3
            else struct.pack(order + "I", values[tag])
        )
        for tag in fields
    )
    exif = (
        exif_directory(256, 16, next_ifd=26, order=order)
        + struct.pack(order + "H", len(fields))
        + entries
        + bytes(4)
        + payload
    )
    fmt = layout if layout in ("JPEG", "PNG") else "WEBP"
    path = photo(tmp_path, f"{SCAB}/leaf.jpg", 8, fmt, exif=exif)
    if fmt == "WEBP":
        data = path.read_bytes()
        pos = data.index(b"EXIF", 30)
        payload = exif[6:] if layout == "webp_raw" else exif
        body = data[8:pos] + b"EXIF" + struct.pack("<I", len(payload)) + payload
        body += bytes(len(payload) % 2)
        path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    if case.startswith("valid"):
        assert len(parse_plantvillage(tmp_path)) == 1
        assert not recwarn.list
    else:
        _reject_before_decode(tmp_path, recwarn)


@pytest.mark.parametrize(
    "damage", ["missing_dht", "bad_dht", "component", "unsupported_sof", "padding"]
)
def test_jpeg_invalid_coding_structure(tmp_path, recwarn, damage):
    path = tmp_path / SCAB / "tiny.jpg"
    path.parent.mkdir()
    with Image.new("L", (1, 1), 128) as image:
        image.save(path, "JPEG")
    data = path.read_bytes()
    if damage in ("missing_dht", "bad_dht"):
        pos = data.index(b"\xff\xc4")
        if damage == "missing_dht":
            length = struct.unpack_from(">H", data, pos + 2)[0]
            data = data[:pos] + data[pos + 2 + length :]
        else:
            # Two one-bit codes would consume the reserved all-ones code.
            counts = bytearray(data[pos + 5 : pos + 21])
            counts[0] = 2
            counts[2] -= 2
            data = data[: pos + 5] + counts + data[pos + 21 :]
    elif damage == "component":
        pos = data.index(b"\xff\xda") + 5
        data = data[:pos] + b"\x00" + data[pos + 1 :]
    elif damage == "unsupported_sof":
        data = data.replace(b"\xff\xc0", b"\xff\xc3", 1)
    else:
        assert data[-3] & 1
        data = data[:-3] + bytes([data[-3] & 0xFE]) + data[-2:]
    path.write_bytes(data)
    _reject_before_decode(tmp_path, recwarn)


def _jpeg_scan_ranges(data):
    # In these generated controls FFDA cannot occur inside stuffed entropy.
    scans = []
    pos = 2
    while (marker := data.find(b"\xff\xda", pos)) != -1:
        start = marker + 2 + struct.unpack_from(">H", data, marker + 2)[0]
        end = start
        while True:
            end = data.index(0xFF, end)
            if data[end + 1] != 0 and not 0xD0 <= data[end + 1] <= 0xD7:
                break
            end += 2
        scans.append((start, end))
        pos = end
    return scans


def _jpeg_segment(marker, payload):
    return struct.pack(">BBH", 0xFF, marker, len(payload) + 2) + payload


def _jpeg_wide_quantization(table):
    assert table[0] < 4 and len(table) == 65
    return bytes([table[0] | 0x10]) + struct.pack(">64H", *table[1:])


def _jpeg_frame_photo(root, frame, mode="RGB"):
    path = root / SCAB / "leaf.jpg"
    path.parent.mkdir()
    with Image.new(mode, (16, 12), 128 if mode == "L" else (128, 30, 50)) as image:
        image.save(path, "JPEG", progressive=frame == 0xC2)
    if frame == 0xC1:
        path.write_bytes(path.read_bytes().replace(b"\xff\xc0", b"\xff\xc1", 1))
    return path


@pytest.mark.parametrize("mode", ["L", "RGB"])
def test_jpeg_missing_final_scan_leaves_orphaned_dht(tmp_path, recwarn, mode):
    path = _jpeg_frame_photo(tmp_path, 0xC2, mode)
    data = path.read_bytes()
    assert len(parse_plantvillage(tmp_path)) == 1
    final_scan = data.rindex(b"\xff\xda")
    _, preceding_scan_end = _jpeg_scan_ranges(data)[-2]
    assert data[preceding_scan_end : preceding_scan_end + 2] == b"\xff\xc4"
    dht_length = struct.unpack_from(">H", data, preceding_scan_end + 2)[0]
    assert preceding_scan_end + 2 + dht_length == final_scan
    eoi = data[-2:]
    assert eoi == b"\xff\xd9"
    # Ending at the prior scan boundary without the orphaned DHT remains valid.
    path.write_bytes(data[:preceding_scan_end] + eoi)
    assert len(parse_plantvillage(tmp_path)) == 1
    path.write_bytes(data[:final_scan] + eoi)
    _reject_before_decode(tmp_path, recwarn)


@pytest.mark.parametrize("mode", ["L", "RGB"])
@pytest.mark.parametrize("frame", [0xC0, 0xC1, 0xC2], ids=["baseline", "extended", "progressive"])
@pytest.mark.parametrize("marker", [0xDB, 0xC4, 0xDD], ids=["dqt", "dht", "dri"])
def test_jpeg_table_segments_require_following_scan(tmp_path, recwarn, mode, frame, marker):
    path = _jpeg_frame_photo(tmp_path, frame, mode)
    data = path.read_bytes()
    if marker == 0xDD:
        segment = _jpeg_segment(marker, bytes(2))  # A zero interval still requires a scan.
    else:
        start = data.index(bytes([0xFF, marker]))
        length = struct.unpack_from(">H", data, start + 2)[0]
        segment = data[start : start + 2 + length]  # Repeat an identical definition.

    frame_start = data.index(bytes([0xFF, frame]))
    path.write_bytes(data[:frame_start] + segment + data[frame_start:])
    assert len(parse_plantvillage(tmp_path)) == 1
    if frame == 0xC2:
        _, first_scan_end = _jpeg_scan_ranges(data)[0]
        path.write_bytes(data[:first_scan_end] + segment + data[first_scan_end:])
        assert len(parse_plantvillage(tmp_path)) == 1

    path.write_bytes(data[:-2] + segment + data[-2:])
    _reject_before_decode(tmp_path, recwarn)
    if marker == 0xDB:
        comment = _jpeg_segment(0xFE, b"synthetic comment")
        path.write_bytes(data[:-2] + segment + comment + data[-2:])
        _reject_before_decode(tmp_path, recwarn)


@pytest.mark.parametrize("frame", [0xC0, 0xC1, 0xC2], ids=["baseline", "extended", "progressive"])
@pytest.mark.parametrize("destination", [2, 3])
@pytest.mark.parametrize("table_class", [0, 1], ids=["dc", "ac"])
def test_jpeg_huffman_destination(tmp_path, recwarn, frame, destination, table_class):
    path = tmp_path / SCAB / "tiny.jpg"
    path.parent.mkdir()
    with Image.new("L", (16, 16), 128) as image:
        image.save(path, "JPEG", progressive=frame == 0xC2)
    data = bytearray(path.read_bytes())
    if frame == 0xC1:
        data[data.index(b"\xff\xc0") + 1] = frame

    # Move matching Huffman definitions and update the scan selectors together.
    pos = 2
    while (marker := data.find(b"\xff\xc4", pos)) != -1:
        pos = marker + 2 + struct.unpack_from(">H", data, marker + 2)[0]
        entry = marker + 4
        while entry < pos:
            if data[entry] == table_class << 4:
                data[entry] |= destination
            entry += 17 + sum(data[entry + 1 : entry + 17])
    for start, _ in _jpeg_scan_ranges(data):
        selector, first, last, approximation = data[start - 4 : start]
        uses_table = last != 0 if table_class else first == 0 and approximation < 16
        if uses_table:
            assert selector == 0
            data[start - 4] = destination << (0 if table_class else 4)
    path.write_bytes(data)
    if frame == 0xC0:
        _reject_before_decode(tmp_path, recwarn)
    else:
        assert len(parse_plantvillage(tmp_path)) == 1
        assert not recwarn.list


@pytest.mark.parametrize("frame", [0xC0, 0xC1, 0xC2], ids=["baseline", "extended", "progressive"])
@pytest.mark.parametrize("destination", [2, 3])
@pytest.mark.parametrize("table_class", [0, 1], ids=["dc", "ac"])
@pytest.mark.parametrize("before_frame", [True, False], ids=["before-sof", "after-sof"])
def test_jpeg_unused_huffman_destination(
    tmp_path, recwarn, frame, destination, table_class, before_frame
):
    path = _jpeg_frame_photo(tmp_path, frame)
    data = path.read_bytes()
    marker = bytes([0xFF, frame]) if before_frame else b"\xff\xda"
    pos = data.index(marker)
    # One one-bit code with symbol zero, at a destination no scan selects.
    payload = bytes([table_class << 4 | destination, 1]) + bytes(16)
    path.write_bytes(data[:pos] + _jpeg_segment(0xC4, payload) + data[pos:])
    if frame == 0xC0:
        _reject_before_decode(tmp_path, recwarn)
    else:
        assert len(parse_plantvillage(tmp_path)) == 1
        assert not recwarn.list


@pytest.mark.parametrize("mode", ["L", "RGB"])
@pytest.mark.parametrize(
    "redefinition",
    [
        "coefficients",
        "precision",
        "restore_coefficients",
        "restore_precision",
        "same_segment",
        "identical",
    ],
)
def test_progressive_jpeg_quantization_redefinition(tmp_path, recwarn, mode, redefinition):
    path = tmp_path / SCAB / "tiny.jpg"
    path.parent.mkdir()
    with Image.new(mode, (16, 16), 128) as image:
        image.save(path, "JPEG", progressive=True)
    data = path.read_bytes()
    assert len(parse_plantvillage(tmp_path)) == 1
    marker = data.index(b"\xff\xdb")
    end = marker + 2 + struct.unpack_from(">H", data, marker + 2)[0]
    original = data[marker + 4 : end]
    assert original[0] == 0 and len(original) == 65
    payload = original
    if redefinition in {"coefficients", "restore_coefficients", "same_segment"}:
        payload = original[:1] + bytes([original[1] + 1]) + original[2:]
    elif redefinition in {"precision", "restore_precision"}:
        payload = _jpeg_wide_quantization(original)
    if redefinition == "same_segment":
        payload += original
    segments = _jpeg_segment(0xDB, payload)
    if redefinition in {"restore_coefficients", "restore_precision"}:
        segments += _jpeg_segment(0xDB, original)
    _, first_scan_end = _jpeg_scan_ranges(data)[0]
    path.write_bytes(data[:first_scan_end] + segments + data[first_scan_end:])
    if redefinition == "identical":
        assert len(parse_plantvillage(tmp_path)) == 1
        assert not recwarn.list
    else:
        _reject_before_decode(tmp_path, recwarn)


@pytest.mark.parametrize("frame", [0xC0, 0xC1, 0xC2], ids=["baseline", "extended", "progressive"])
@pytest.mark.parametrize("before_frame", [True, False], ids=["before-sof", "after-sof"])
def test_jpeg_wide_initial_quantization(tmp_path, recwarn, frame, before_frame):
    path = _jpeg_frame_photo(tmp_path, frame)
    data = path.read_bytes()
    marker = data.index(b"\xff\xdb")
    end = marker + 2 + struct.unpack_from(">H", data, marker + 2)[0]
    segment = _jpeg_segment(0xDB, _jpeg_wide_quantization(data[marker + 4 : end]))
    data = data[:marker] + data[end:]
    pos = marker if before_frame else data.index(b"\xff\xda")
    path.write_bytes(data[:pos] + segment + data[pos:])
    _reject_before_decode(tmp_path, recwarn)


@pytest.mark.parametrize("frame", [0xC0, 0xC1, 0xC2], ids=["baseline", "extended", "progressive"])
def test_jpeg_scan_components_follow_frame_order(tmp_path, recwarn, frame):
    path = _jpeg_frame_photo(tmp_path, frame)
    assert len(parse_plantvillage(tmp_path)) == 1
    data = path.read_bytes()
    scan = data.index(b"\xff\xda")
    assert data[scan + 4] == 3
    second = data[scan + 7 : scan + 9]
    third = data[scan + 9 : scan + 11]
    path.write_bytes(data[: scan + 7] + third + second + data[scan + 11 :])
    _reject_before_decode(tmp_path, recwarn)


@pytest.mark.parametrize("progressive", [False, True])
def test_jpeg_entropy_completeness(tmp_path, recwarn, progressive):
    with Image.new("RGB", (64, 64), (128, 45, 14)) as image:
        path = tmp_path / SCAB / "leaf.jpg"
        path.parent.mkdir()
        image.save(path, "JPEG", progressive=progressive)
    original = path.read_bytes()
    assert len(parse_plantvillage(tmp_path)) == 1
    scans = _jpeg_scan_ranges(original)
    assert len(scans) > 1 if progressive else len(scans) == 1
    for start, end in scans:
        for keep in {1, 2, 4, end - start - 1}:
            if keep >= end - start:
                continue
            path.write_bytes(original[: start + keep] + original[end:])
            _reject_before_decode(tmp_path, recwarn)
        if end - start > 4:
            path.write_bytes(original[:end] + b"\x7f" + original[end:])
            _reject_before_decode(tmp_path, recwarn)


@pytest.mark.parametrize("progressive", [False, True])
def test_jpeg_tiny_low_entropy(tmp_path, progressive):
    path = tmp_path / SCAB / "tiny.jpg"
    path.parent.mkdir()
    with Image.new("L", (1, 1), 128) as image:
        image.save(path, "JPEG", progressive=progressive)
    assert len(parse_plantvillage(tmp_path)) == 1


@pytest.mark.parametrize(
    "case",
    [
        "single",
        "multi",
        "adam7",
        "no_checksum",
        "minus_five",
        "truncated",
        "trailing",
        "too_short",
        "too_long",
    ],
)
def test_png_idat_stream(tmp_path, recwarn, case):
    width, height = 255, 99
    adam7 = case == "adam7"
    if adam7:
        passes = [(32, 13), (32, 13), (64, 12), (64, 25), (128, 25), (127, 50), (255, 49)]
        raw = b"".join((b"\x00" + bytes((w + 7) // 8)) * h for w, h in passes)
        depth, color = 1, 0
    else:
        raw = (b"\x00" + b"\x01\x02\x03" * width) * height
        depth, color = 8, 2
    if case == "too_short":
        raw = raw[:-1]
    elif case == "too_long":
        raw += b"\x00"
    stream = compress(raw)
    if case in ("no_checksum", "minus_five", "truncated"):
        stream = stream[: {"no_checksum": -4, "minus_five": -5, "truncated": 6}[case]]
    elif case == "trailing":
        stream += b"\x00"
    header = struct.pack(">IIBBBBB", width, height, depth, color, 0, 0, adam7)
    parts = [stream[:5], stream[5:-2], stream[-2:]] if case == "multi" else [stream]
    path = photo(tmp_path, f"{SCAB}/test.png", 6)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + b"".join(_png_chunk(b"IDAT", segment) for segment in parts)
        + _png_chunk(b"IEND", b"")
    )
    if case in ("single", "multi", "adam7"):
        assert len(parse_plantvillage(tmp_path)) == 1
    else:
        _reject_before_decode(tmp_path, recwarn)


def test_manifest_omitted_and_explicit_null(village, tmp_path):
    run = build_splits(village)
    splits = run["splits"]
    verify_no_leakage(**run)
    verify_no_leakage(splits)
    splits["test"].append(splits["train"].pop())
    verify_no_leakage(splits)
    with pytest.raises(ValueError, match="mismatch"):
        verify_no_leakage(**run)
    for bad in (json.loads("null"), [], False, "manifest"):
        invalid = dict(run, manifest=bad)
        with pytest.raises(ValueError, match="Malformed dataset manifest"):
            verify_no_leakage(**invalid)
        with pytest.raises(ValueError, match="Malformed dataset manifest"):
            write_artifacts(tmp_path / "invalid", **invalid)
        assert not (tmp_path / "invalid").exists()

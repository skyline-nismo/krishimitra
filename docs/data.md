# Preparing the Card 1C datasets

Keep source archives, photographs, split lists and generated JSON **outside Git**. Use
a separate local root for each source and a new output directory for each run. The
preparation code reads local data only. It never downloads, trains or publishes.

## Sources and use

| Source | Role | Review before use or redistribution |
| --- | --- | --- |
| [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage), [paper](https://doi.org/10.3389/fpls.2016.01419) | Color configuration for train, validation and held-out test | Record the exact release, original split list, attribution and applicable image terms. Check the source archive against the mirror. |
| [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) | Upstream test reserved for independent evaluation | Check the repository terms and rights to the original photographs and crops separately. |
| [Paddy Doctor](https://paddydoc.github.io/dataset/) | Separate rice evaluation and expansion pool | Identify the labelled release and check its licence, citation and any distribution or competition conditions. |
| Independent phone photos | Field evaluation only | Obtain consent for the intended use. Use nonidentifying filenames and session IDs, remove location metadata and restrict access. |

Record the review with the private snapshot. Until rights are confirmed, withhold
images, derivatives and manifests from redistribution. A release being downloadable
does not establish permission. Relative filenames and hashes may also be sensitive.

## Local inputs

Pass the PlantVillage root containing `Crop___Disease/` or `Crop___healthy/`.
The parser also accepts `train/`, `test/` and view folders such as
`train/color/Apple___healthy/`. Use color for the experiment. If grayscale or
segmented copies are present, they share the original leaf group. Supply the
original leaf table when filenames do not identify physical leaves.

For field fine-tuning, keep separate PlantDoc roots. Prepare only upstream
`train/` as `plantdoc_train` and only upstream `test/` as `plantdoc`.
For expansion use `train/<label>/<file>` below a neutral root, or pass a root
named `train` or `plantdoc_train` containing `<label>/<file>`. For evaluation use
`test/<label>/<file>` below a neutral root or a separate flat test root such
as `plantdoc_test/<label>/<file>`. Never combine partitions. Both preparation
and replay reject opposite-role roots. Keep the reviewed upstream split intact
when extracting files. Directory names alone cannot prove their origin.
Supply `--extra-splits` and `--extra-root` when evaluating mixed runs.

Paddy Doctor takes labelled folders such as `train_images/blast/` and
`train_images/normal/`. Use phone folders of the form
`session-id/Apple___healthy/photo.png`. Group all photos from the same session
together. Use stable source photo IDs across crops and globally distinct IDs for
unrelated photos. The parser skips text, Markdown, CSV and JSON sidecars.

Only use folder inference when the filename stem identifies the original. The
parser folds case and removes chained variant suffixes such as `_flip`, `_rot`,
`_aug`, `_copy`, `_0deg`, `_90deg`, `_180deg`, `_270deg`, `_masked`,
`_segmented`, `_grayscale`, `_crop_2` and `_rot_90_deg`. A chain of indices after
a named augmentation belongs to that augmentation. For example, `leafA.png`
and `leafA_flip_horizontal_2_3.png` share one leaf. Folder inference also
removes a single trailing underscore index. Supply authoritative `leaf_id` values
to keep numbered originals such as `plant_1` and `plant_2` distinct.

### When loader metadata is missing

Stop the build if a loader supplies only paths or lacks usable labels or grouping
IDs. Recover the original archive, class manifest, leaf or source-photo table and
official split lists for the same release. Join on stable relative image paths and
reconcile missing or conflicting rows before continuing. Pass the resulting rows
to the parser. Never invent IDs from row positions or infer healthy status from
an unspecified leaf. Keep unresolved material out of the experiment.

Each row needs `path` relative to its dataset root, `source_label`, and either
`leaf_id` for PlantVillage or `source_photo_id` for the other sources. Field
photos also need `session_id`. If any PlantVillage row has an official assignment,
every row must have one. Use `train` or `test` folders or supply `official_partition`
explicitly for flat archives. Training-only official input leaves test empty.
Only a fully unpartitioned pool gets a new test split. Every row must refer
to a regular local image.

```python
from krishimitra.ml.dataset import (
    build_splits,
    parse_plantvillage,
    parse_plantdoc,
    parse_paddy_doctor,
    verify_no_leakage,
    write_artifacts,
)

# Supply local roots and the recovered PlantVillage rows for this snapshot.
records = parse_plantvillage(village_root, rows=village_rows)
records += parse_plantdoc(doc_root)
records += parse_paddy_doctor(paddy_root)
# Optionally add parse_field_photos(field_root) before deduplication.
run = build_splits(records, seed=42)
verify_no_leakage(**run)
write_artifacts(new_output_directory, **run)
```

For a validated folder layout omit `rows`. Include every pool in one build so
cross-pool duplicates are visible. The writer verifies again and refuses to
overwrite an existing directory.

## Labels and release decisions

`src/krishimitra/ml/labels.json` fixes PlantVillage indices 0–37 and Paddy Doctor
indices 38–47 in source-label order within each dataset. Paddy Doctor `normal`
maps to healthy. The PlantDoc crosswalk reuses PlantVillage indices and keeps
the original label and dataset on each record. For example, `Apple Scab Leaf`
maps to `Apple___Apple_scab`. Match explicit aliases only, ignoring case and
spacing or underscore differences. Quarantine generic labels such as `leaf spot`
and any unmapped PlantDoc label. Reject unknown canonical classes in other pools.
The Hindi display slot stays null pending language review.

A class-level eligibility flag describes whether the taxonomy can support a
claim. Blueberry, orange, raspberry, soybean and squash are one-sided in the
PlantVillage contract. Report healthy-only or disease-only crops again for each
dataset and partition after exclusions. They cannot support user-facing claims.
All prepared records remain ineligible pending independent validation. Rice stays
disabled until a separate Paddy Doctor evaluation passes and is reviewed. This
pipeline grants no release approval.

## Split and audit rules

- Accept single-frame JPEG, PNG and WebP up to 8 MiB encoded and 24 million pixels. Verify and
  decode the bytes before using their SHA-256. Reject corrupt or linked inputs.
- Quarantine every copy of a repeated hash, including within one pool, and
  exclude related views in the affected groups. Record conflicting labels
  separately. Never move an official test image into training to resolve a
  conflict. Stop if an official test leaf also occurs outside test.
- Sort leaf IDs within each class and shuffle with a local seeded generator.
  With official test data, keep its assignments and reserve about one eighth of
  training groups for validation, targeting 70/10/20 for an 80/20 source.
  Otherwise target 70/15/15. Round the combined holdout per class and give
  validation the extra group when the holdout is odd. With at least three
  groups in an unpartitioned class, reserve one for each split. Keep at least
  one training group if available. Small classes and unequal group sizes can shift
  image ratios. Review empty partitions and exclusions before using a split.
- Tune only on PlantVillage validation and, for field runs, the validation subset
  of upstream PlantDoc training. Keep both test sets, Paddy Doctor
  and phone captures separate. Never use external results for training,
  threshold selection or model selection.
- `manifest.json` contains the seed, source and grouping metadata, label contract,
  accepted assignments, quarantine reasons and per-class and per-crop reports.
  `splits.json` contains active partitions, evaluation pools, source metadata and
  counts. Keep `external_pools` as an object with empty lists for unused pools.
  A JSON null is invalid. Image paths are relative POSIX paths within each dataset root.
- Verify the saved splits and external pools with the matching manifest before
  use. Verification checks group isolation, hashes, labels, paths, gates and a
  deterministic replay. Rebuild from the original bytes if files change.
  Hashes identify exact duplicates. Re-encoded or unrecorded related images
  require reliable group metadata and a provenance review.

# KrishiMitra Card 1D model card

The measured candidate uses MobileNetV3-Small with a classification head sized
to the active labels. Output indices are contiguous and each maps to a label in
the run configuration. The
canonical label map reserves indices 0–37 for PlantVillage and 38–47 for Paddy
Doctor. A registry entry may declare a local taxonomy with a null canonical
index. Such a taxonomy needs a canonical mapping before integration into inference.

## Data

- PlantVillage uses the color view of `mohanty/PlantVillage`, revision
  `9e97599868962bd0079b8db4b7f1efa9185fa1e7`, under CC BY-SA 3.0. The reference
  archive SHA-256 is
  `fba30c6a7965e49be94b47a62f8aff6cfb1c35c27f475f22092b56db41745e84`.
  Confirm the archive hash and terms before training. Preparation consumes an
  extracted local snapshot and audits image hashes and split assignments.
- The historical `model-v0.1.0` used PlantVillage alone for training.
  PlantDoc was reserved for independent external evaluation.
  MangoLeafBD has a future training slot with eight classes, about 4,000 images
  and about 1,800 leaves. [MangoLeafBD DOI](https://doi.org/10.17632/hxsnvwty3r.1)
- Official test assignments stay held out. Leaf-map groups, crop aliases and
  normalized fallback names keep related views together where identifiable.
  The audit quarantines repeated hashes, groups crossing official splits and
  contradictory leaf IDs for related views. Distinct crops can reuse a camera
  filename after different capture prefixes. Training and evaluation require
  the adjacent audit manifest and replay the seeded assignments before use.
  Keep the original `splits/color_{train,test}.txt` and
  `leaf_grouping/leaf-map.json` under the trusted PlantVillage root. New preparation
  runs pin paths, groups, image hashes and exclusions in a digest beside the lists
  (`splits/krishimitra-strict.sha256` or `splits/krishimitra-relaxed.sha256` for
  JPEG quirks). Keep this file with the trusted lists for image-free replay.
  Even `--overwrite` preserves the digest. Use a fresh trusted snapshot if the
  inventory changes. The pinned historical T4 split predates this requirement.
  New audits record `training_release_eligible` by active
  label separately from the canonical taxonomy in `labels`.
  Filename grouping cannot identify every re-encoding or related leaf.

## T4 training run

The PlantVillage run trained all 38 classes for 15 epochs on an NVIDIA T4 with
seed 42, CUDA automatic mixed precision, batch size 64 and learning rate
`0.0002`. It used ImageNet pretrained weights and froze the backbone for the
first two epochs. The grouped split passed the leakage audit with 37,890 training,
5,365 validation and 10,438 held-out test images. The audit quarantined 612 images.
Epoch 15 had the highest uncalibrated validation macro F1 (0.983016) and
supplied the checkpoint for calibration and export.

## Preprocessing and decisions

Apply EXIF orientation and convert to RGB. Resize bilinearly to fit 224 × 224
using nearest half-up dimensions. Center the result on RGB `[128, 128, 128]`
padding, flooring the top and left offsets. Divide by 255 and normalize with
ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation
`[0.229, 0.224, 0.225]`. ONNX input is float32 NCHW `image`. Output `logits`
uses the active class mapping from the candidate manifest.

Apply softmax to logits divided by the fitted temperature. Return
`identified` when both top probability and the gap to the runner-up meet their
thresholds. Otherwise return `uncertain`. Fit temperature by minimizing NLL on
one seeded half of the validation leaf groups. On the other half, search both
thresholds in steps of 0.05 to maximize macro F1, breaking ties by fewer
false-healthy calls and then higher coverage. A single validation group uses
temperature 1 and supplies threshold selection. Use the validation report as
a calibration diagnostic and freeze its parameters before final test. The
false-healthy denominator includes every labelled diseased case, including
abstentions. Per-crop precision and recall count exact class hits.

The fitted temperature was `1.1126`, with a minimum confidence of `0.60` and
a minimum margin of `0.25`. Temperature fitting and threshold selection each
used 995 validation leaf groups.

## Measured PlantVillage results

| Calibrated metric | Validation | Held-out test |
| --- | ---: | ---: |
| Macro F1 | 0.981907 | 0.989128 |
| Answered coverage | 99.2731% (5,326 / 5,365) | 99.6934% (10,406 / 10,438) |
| Error among answered | 0.8074% | 0.5478% |
| False-healthy count / labelled diseased | 2 / 3,876 | 0 / 7,641 |
| False-healthy rate | 0.000516 | 0.0 |
| False-healthy rate, Wilson 95% CI | [0.000142, 0.001880] | [0.0, 0.000502] |

| Crop | Validation precision | Validation recall | Test precision | Test recall |
| --- | ---: | ---: | ---: | ---: |
| Apple | 1.000000 | 0.987382 | 0.994992 | 0.988391 |
| Bell pepper | 1.000000 | 1.000000 | 1.000000 | 0.997773 |
| Blueberry | 1.000000 | 0.992701 | 1.000000 | 0.993827 |
| Cherry | 1.000000 | 0.965174 | 1.000000 | 1.000000 |
| Corn | 0.985207 | 0.973684 | 0.978571 | 0.975089 |
| Grape | 0.987805 | 0.983010 | 0.998675 | 0.997354 |
| Orange | 1.000000 | 0.998088 | 1.000000 | 1.000000 |
| Peach | 1.000000 | 1.000000 | 0.991883 | 0.996737 |
| Potato | 0.989691 | 0.872727 | 0.997375 | 0.931373 |
| Raspberry | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| Soybean | 1.000000 | 0.998092 | 0.998971 | 0.997945 |
| Squash | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| Strawberry | 0.993243 | 0.993243 | 1.000000 | 0.996429 |
| Tomato | 0.983435 | 0.987251 | 0.990654 | 0.991745 |

ONNX Runtime CPU parity against PyTorch for the opset 18 export covered three
synthetic examples across batches of size one and two. It measured a maximum
absolute logit error of `2.48e-5`, label agreement of `1.0`, and zero changes
in the calibrated identify-or-abstain decision.

The three-block CNN comparator, the independent PlantDoc evaluation on
natural-background field images, and real-device latency and memory measurements
are pending.

## Offline workflow

The primary `labels_sha256` hashes LF-normalized label bytes. The manifest
preserves the T4 checkpoint's original digest in `legacy_labels_sha256_crlf`.
Loading that checkpoint verifies the CRLF digest and active class mapping
against the canonical labels before converting the digest.

Run from the repository root with the isolated ML environment. These commands
assume a reviewed local PlantVillage snapshot and a CUDA-enabled PyTorch and
TorchVision installation for T4. For a generated CPU fixture, use
`python -m ml.check_ml`. MobileNet pretrained initialization requires its
weights in the local Torch Hub checkpoint cache. The example uses random
initialization. Write run data and candidate manifests under ignored
`artifacts/` or outside the repository.

```sh
python ml/prepare.py --dataset plantvillage --root data/raw/plantvillage
python ml/train.py --splits artifacts/splits/plantvillage/splits.json --root data/raw/plantvillage --model mobilenet_v3_small --out-dir artifacts/experiment/mobilenet_v3_small --device cuda --amp --no-pretrained
python ml/evaluate.py --checkpoint artifacts/experiment/mobilenet_v3_small/best.pt --splits artifacts/splits/plantvillage/splits.json --root data/raw/plantvillage --split val --out-dir artifacts/experiment/eval
python ml/evaluate.py --checkpoint artifacts/experiment/mobilenet_v3_small/best.pt --splits artifacts/splits/plantvillage/splits.json --root data/raw/plantvillage --split test --final --out-dir artifacts/experiment/eval
python ml/export.py --checkpoint artifacts/experiment/mobilenet_v3_small/best.pt --out artifacts/experiment/leaf.onnx --calibration artifacts/experiment/eval/calibration.json --manifest-out artifacts/experiment/candidate_manifest.json
```

To regenerate the tracked manifest from the original T4 run and its original
split audit, run the following command separately.

```sh
python -m ml.report_import --run artifacts/runs/plantvillage_t4 --splits artifacts/splits/plantvillage/splits.json
```

Pass `--root` to the importer if the source snapshot is outside the registry
default. The importer checks the checkpoint configuration and training
fingerprint against the audited splits and rejects smoke runs. It hashes
the checkpoint, ONNX file, calibration, splits and both
reports. It checks class support against the audited rows and recomputes
metrics from each confusion matrix. The T4 reports bind the split through
the calibration hash. New reports also record the split hash directly.
The manifest stores both report hashes in `report_sha256`.

An explicit preparation run can audit a disabled registry entry. Review its
taxonomy and grouping, then enable the entry and regenerate its splits before
training or evaluation.

## PlantDoc field fine-tuning

The field workflow uses two entries in `ml/datasets.json`. Keep their roots
separate as described in [data preparation](data.md).

| Dataset | Role | Upstream partition |
| --- | --- | --- |
| `plantdoc_train` | `train_expansion` | `train` |
| `plantdoc` | `external_test` | `test` |

Both entries use the authoritative `crosswalk` in
`src/krishimitra/ml/labels.json`. Excluded and unapproved aliases stay in
quarantine. Generic leaf folders do not imply healthy leaves.
Supply `--extra-splits` and `--extra-root` for mixed training and evaluation.
Initialization requires the same primary inventory and every extra inventory
used by the parent checkpoints. Resume from the run's own `last.pt` with the
original settings, including the planned epoch count.

Pass `--training-splits` with the original audited
training split file to both external preparation and final evaluation. Set
`--training-root` for a non-default training snapshot. Either step rejects
image hashes, source groups or normalized photo IDs shared with training or
validation, even when the labels differ.
Other folder datasets receive a seeded group split
around 70/15/15. A local taxonomy can declare a crop and an exhaustive
`healthy_folders` list when all other class folders denote disease.

## Scope

These results apply to single leaves photographed under controlled PlantVillage
studio conditions. This candidate is for non-clinical use and provides no
pesticide prescriptions or whole-plant health claims. Blueberry, orange,
raspberry, soybean and squash are release-ineligible because PlantVillage has
only healthy or only diseased labels for each of those crops. Any additional
crop losing one category in the active training set is also ineligible.

The manifest status is `approved` (`model_version` `0.1.0`) and points to the
pinned `model-v0.1.0` release asset (`leaf.onnx`). The weights remain trained on
PlantVillage lab images and still require real-world field validation.

Distributed `leaf.onnx` weights derived from `mohanty/PlantVillage` carry
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).

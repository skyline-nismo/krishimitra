"""Prepare local, labelled archives without importing the application or a training stack."""

import hashlib
import json
import os
import random
import re
import struct
import zlib
from array import array
from collections import Counter, defaultdict
from collections.abc import Mapping
from copy import deepcopy
from io import BytesIO
from math import ceil
from pathlib import Path, PurePosixPath

from PIL import Image

PV = "plantvillage"
DOC = "plantdoc"
PADDY = "paddy_doctor"
FIELD = "field"
SOURCES = {
    PV: "https://huggingface.co/datasets/mohanty/PlantVillage",
    DOC: "https://github.com/pratikkayal/PlantDoc-Dataset",
    PADDY: "https://paddydoc.github.io/dataset/",
    FIELD: "Independent consented phone captures",
}
PARTITIONS = ("train", "val", "test")
EXTERNAL = (DOC, PADDY, FIELD)
GROUP_KEYS = ("leaf_id", "source_photo_id", "session_id")
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 24_000_000
FORMATS = ("JPEG", "PNG", "WEBP")


def _key(text):
    return re.sub(r"[\s_]+", " ", text).strip().casefold()


def _one_sided(records):
    categories = defaultdict(set)
    for record in records:
        categories[record["crop"]].add(record["health_category"])
    return {crop: next(iter(values)) for crop, values in categories.items() if len(values) == 1}


def validate_labels(labels):
    if not isinstance(labels, list) or len(labels) != 48:
        raise ValueError("Expected 38 PlantVillage and 10 Paddy Doctor classes")
    previous = ""
    for i, label in enumerate(labels):
        if not isinstance(label, dict) or any(
            not isinstance(label.get(k), str) or not label[k].strip()
            for k in ("source_label", "crop", "condition", "display_name_en")
        ):
            raise ValueError("Incomplete canonical label")
        source = PV if i < 38 else PADDY
        if i == 38:
            previous = ""
        if (
            type(label.get("class_index")) is not int
            or label["class_index"] != i
            or label.get("dataset_source") != source
            or label["source_label"] <= previous
        ):
            raise ValueError("Invalid canonical class_index or source label order")
        previous = label["source_label"]
        healthy = label["condition"] == "healthy"
        if (
            label.get("health_category") != ("healthy" if healthy else "disease")
            or (label["crop"] == "rice") != (source == PADDY)
            or "display_name_hi" not in label
            or not isinstance(label["display_name_hi"], str | None)
            or type(label.get("release_eligible")) is not bool
        ):
            raise ValueError("Invalid canonical label metadata")
    one_sided = _one_sided(labels)
    for label in labels:
        if label["release_eligible"] and label["crop"] in {"rice", *one_sided}:
            raise ValueError("Rice and one-sided crops cannot be released")


def _label_index(data):
    labels = data["labels"]
    validate_labels(labels)
    index = {PV: {}, DOC: {}, PADDY: {}, FIELD: {}}
    for label in labels:
        for dataset in (label["dataset_source"], FIELD):
            index[dataset][_key(label["source_label"])] = label
    crosswalk = data["crosswalk"]
    if crosswalk["dataset_source"] != DOC:
        raise ValueError("Invalid external dataset")
    excluded = {_key(name) for name in crosswalk["exclusions"]}
    for alias, i in crosswalk["overlaps"].items():
        name = _key(alias)
        if name in excluded or name in index[DOC] or type(i) is not int or not 0 <= i < 38:
            raise ValueError("Invalid PlantDoc crosswalk")
        index[DOC][name] = labels[i]
    return index, excluded


CONTRACT = json.loads(Path(__file__).with_name("labels.json").read_text(encoding="utf-8"))
INDEX, EXCLUDED = _label_index(CONTRACT)


def _check_size(width, height):
    if not 0 < width * height <= MAX_PIXELS:
        raise ValueError


def _webp_dimensions(header):
    # Like scans.py, check the canvas before Pillow can allocate it during open.
    chunk = header[12:16]
    if chunk == b"VP8 " and len(header) >= 30 and header[23:26] == b"\x9d\x01\x2a":
        return tuple(int.from_bytes(header[i : i + 2], "little") & 0x3FFF for i in (26, 28))
    if chunk == b"VP8L" and len(header) >= 25 and header[20] == 0x2F:
        bits = int.from_bytes(header[21:25], "little")
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    if chunk == b"VP8X" and len(header) >= 30:
        return tuple(int.from_bytes(header[i : i + 3], "little") + 1 for i in (24, 27))
    raise ValueError("Invalid WebP header")


def _png_scanline_bytes(width, height, depth, color, interlace):
    depths = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    if depth not in depths.get(color, ()) or interlace not in (0, 1):
        raise ValueError
    passes = (
        (
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        )
        if interlace
        else ((0, 0, 1, 1),)
    )
    return sum(
        ((height - y + dy - 1) // dy)
        * (1 + (((width - x + dx - 1) // dx) * depth * channels[color] + 7) // 8)
        for x, y, dx, dy in passes
        if x < width and y < height
    )


def _check_png(data):
    if data[8:16] != b"\0\0\0\rIHDR":
        raise ValueError
    width, height, depth, color, compression, filtering, interlace = struct.unpack_from(
        ">IIBBBBB", data, 16
    )
    _check_size(width, height)
    if compression or filtering:
        raise ValueError
    remaining = _png_scanline_bytes(width, height, depth, color, interlace)
    inflater = zlib.decompressobj()
    source = memoryview(data)
    saw_idat = ended_idat = False
    # Pillow's verify() stops at the IEND type, before its checksum.
    offset = 8
    while offset + 12 <= len(data):
        chunk = data[offset + 4 : offset + 8]
        end = offset + 8 + int.from_bytes(data[offset : offset + 4], "big")
        if chunk == b"IHDR" and offset != 8:
            raise ValueError
        if end + 4 > len(data) or chunk in (b"acTL", b"fcTL", b"fdAT"):
            raise ValueError
        if zlib.crc32(source[offset + 4 : end]) != int.from_bytes(data[end : end + 4], "big"):
            raise ValueError
        if chunk == b"eXIf":
            _check_exif(data[offset + 8 : end])
        if chunk == b"IDAT":
            if ended_idat:
                raise ValueError
            saw_idat = True
            for pos in range(offset + 8, end, 65536):
                pending = source[pos : min(pos + 65536, end)]
                while pending:
                    remaining -= len(inflater.decompress(pending, min(65536, remaining + 1)))
                    if remaining < 0 or inflater.unused_data:
                        raise ValueError
                    pending = inflater.unconsumed_tail
        elif saw_idat:
            ended_idat = True
        if chunk == b"IEND":
            if (
                end != offset + 8
                or end + 4 != len(data)
                or remaining
                or not inflater.eof
                or inflater.unconsumed_tail
                or inflater.unused_data
            ):
                raise ValueError
            return
        offset = end + 4
    raise ValueError


def _check_exif(tiff):
    if tiff[:4] not in (b"II*\0", b"MM\0*"):
        raise ValueError
    order = "<" if tiff[:2] == b"II" else ">"
    # Bytes per component, indexed by the TIFF field type.
    widths = (0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8, 4)
    pending = [struct.unpack_from(order + "I", tiff, 4)[0]]
    seen = set()
    # Bound traversal even when malformed directories overlap or point back to IFD0.
    remaining = len(tiff) - 8
    while pending:
        offset = pending.pop()
        if offset < 8 or offset in seen:
            raise ValueError
        seen.add(offset)
        count = struct.unpack_from(order + "H", tiff, offset)[0]
        end = offset + 2 + 12 * count
        remaining -= 6 + 12 * count
        if end + 4 > len(tiff) or remaining < 0:
            raise ValueError
        thumbnail = {}
        for pos in range(offset + 2, end, 12):
            tag, kind, items, value = struct.unpack_from(order + "HHII", tiff, pos)
            if not 0 < kind < len(widths) or not items:
                raise ValueError
            size = widths[kind] * items
            if size > 4 and (value < 8 or value + size > len(tiff)):
                raise ValueError
            if tag in (0x8769, 0x8825, 0xA005):
                if kind not in (4, 13) or items != 1:
                    raise ValueError
                pending.append(value)
            if tag in (0x0201, 0x0202):
                if kind not in (3, 4) or items != 1 or tag in thumbnail:
                    raise ValueError
                thumbnail[tag] = (
                    struct.unpack_from(order + "H", tiff, pos + 8)[0] if kind == 3 else value
                )
        if thumbnail:
            start = thumbnail.get(0x0201, 0)
            length = thumbnail.get(0x0202, 0)
            if start < 8 or not 0 < length <= len(tiff) - start:
                raise ValueError
        following = struct.unpack_from(order + "I", tiff, end)[0]
        if following:
            pending.append(following)


class _JPEGEntropy:
    def __init__(self, data, pos):
        self.data = data
        self.pos = pos
        self.byte = self.available = 0

    def bits(self, count):
        value = 0
        while count:
            if not self.available:
                self.byte = self.data[self.pos]
                self.pos += 1
                if self.byte == 255:
                    if self.data[self.pos] != 0:
                        raise ValueError
                    self.pos += 1
                self.available = 8
            take = min(count, self.available)
            self.available -= take
            count -= take
            value = (value << take) | ((self.byte >> self.available) & ((1 << take) - 1))
        return value

    def symbol(self, table):
        code = 1
        for _ in range(16):
            code = (code << 1) | self.bits(1)
            if code in table:
                return table[code]
        raise ValueError

    def marker(self):
        padding = self.available
        if self.bits(padding) != (1 << padding) - 1:
            raise ValueError
        return _jpeg_marker(self.data, self.pos)


def _jpeg_marker(data, pos):
    if data[pos] != 255:
        raise ValueError
    while data[pos] == 255:
        pos += 1
    if data[pos] == 0:
        raise ValueError
    return data[pos], pos + 1


def _jpeg_huffman(payload, tables, max_destination):
    if not payload:
        raise ValueError
    while payload:
        selector = payload[0]
        counts = payload[1:17]
        size = sum(counts)
        table_class, destination = divmod(selector, 16)
        if table_class > 1 or destination > max_destination or not 0 < size <= 256:
            raise ValueError
        if len(payload) < 17 + size:
            raise ValueError
        values = iter(payload[17 : 17 + size])
        table = {}
        code = 0
        for width, count in enumerate(counts, 1):
            code <<= 1
            # All-ones codes are reserved for distinguishing entropy from padding.
            if code + count >= 1 << width:
                raise ValueError
            for assigned in range(code, code + count):
                symbol = next(values)
                if (table_class == 0 and symbol > 11) or (table_class == 1 and symbol & 15 > 10):
                    raise ValueError
                table[(1 << width) | assigned] = symbol
            code += count
        if len(set(table.values())) != size:
            raise ValueError
        tables[selector] = table
        payload = payload[17 + size :]


def _jpeg_quantization(payload, tables):
    if not payload:
        raise ValueError
    while payload:
        precision, number = divmod(payload[0], 16)
        if precision != 0 or number > 3 or len(payload) < 65:
            raise ValueError
        coefficients = tuple(payload[1:65])
        if not all(coefficients):
            raise ValueError
        definition = (precision, coefficients)
        previous, generation = tables.get(number, (None, 0))
        if previous is not None and previous != definition:
            generation += 1
        tables[number] = (definition, generation)
        payload = payload[65:]


def _jpeg_ac(bits, table, first, last, mask, eob, *, progressive, refine):
    k = first
    while not eob and k <= last:
        zeros, size = divmod(bits.symbol(table), 16)
        if not size and zeros != 15:
            if not progressive and zeros:
                raise ValueError
            eob = (1 << zeros) + bits.bits(zeros)
            break
        if refine and size > 1:
            raise ValueError
        if refine and size:
            bits.bits(1)  # Sign of a newly nonzero coefficient.
        run = zeros if size else 16
        while k <= last:
            if mask & (1 << k):
                bits.bits(1)
            elif run:
                run -= 1
                if not run and not size:
                    k += 1
                    break
            else:
                break
            k += 1
        if run or (size and k > last):
            raise ValueError
        if size:
            if not refine:
                bits.bits(size)
            mask |= 1 << k
            k += 1
    if eob:
        if refine:
            # Refinement bits for existing coefficients do not change the nonzero mask.
            bits.bits(((mask & ((1 << (last + 1)) - 1)) >> k).bit_count())
        eob -= 1
    return mask, eob


class _JPEGFrame:
    def __init__(self, marker, header):
        self.marker = marker
        precision, height, width, count = struct.unpack_from(">BHHB", header)
        _check_size(width, height)
        if precision != 8 or not 1 <= count <= 4 or len(header) != 6 + 3 * count:
            raise ValueError
        self.components = {}
        for i in range(6, len(header), 3):
            component, sampling, quant = header[i : i + 3]
            h, v = divmod(sampling, 16)
            if component in self.components or not 1 <= h <= 4 or not 1 <= v <= 4 or quant > 3:
                raise ValueError
            self.components[component] = (h, v, quant)
        self.component_order = {key: index for index, key in enumerate(self.components)}
        max_h = max(h for h, _, _ in self.components.values())
        max_v = max(v for _, v, _ in self.components.values())
        self.mcus = (ceil(width / (8 * max_h)), ceil(height / (8 * max_v)))
        self.blocks = {
            key: (ceil(width * h / (8 * max_h)), ceil(height * v / (8 * max_v)))
            for key, (h, v, _) in self.components.items()
        }
        self.approximation = {key: [-1] * 64 for key in self.components}
        self.component_quantization = {}
        self.nonzero = {}
        # Bit reads are bounded by the encoded input size. Also bound cheap blocks in EOB runs.
        self.blocks_left = 16_000_000

    def scan(self, header, bits, tables, quantization, interval):
        count = header[0]
        if not 1 <= count <= len(self.components) or len(header) != 4 + 2 * count:
            raise ValueError
        first, last, approximation = header[-3:]
        high, low = divmod(approximation, 16)
        progressive = self.marker == 0xC2
        if progressive:
            if (
                not first <= last <= 63
                or (first == 0 and last != 0)
                or (first > 0 and count != 1)
                or low > 13
                or (high and high != low + 1)
            ):
                raise ValueError
        elif (first, last, high, low) != (0, 63, 0, 0):
            raise ValueError
        scan = []
        previous_index = -1
        max_selector = 1 if self.marker == 0xC0 else 3
        for i in range(1, 1 + 2 * count, 2):
            key, selector = header[i : i + 2]
            dc, ac = divmod(selector, 16)
            index = self.component_order.get(key, -1)
            if index <= previous_index or max(dc, ac) > max_selector:
                raise ValueError
            previous_index = index
            h, v, quant = self.components[key]
            table = quantization.get(quant)
            if table is None:
                raise ValueError
            if progressive:
                snapshot = (quant, *table)
                if self.component_quantization.setdefault(key, snapshot) != snapshot:
                    raise ValueError
            precision = self.approximation[key]
            if (first and precision[0] < 0) or any(
                previous != (high if high else -1) for previous in precision[first : last + 1]
            ):
                raise ValueError
            precision[first : last + 1] = [low] * (last - first + 1)
            dc_table = tables.get(dc)
            ac_table = tables.get(16 + ac)
            if (not first and not high and not dc_table) or (last and not ac_table):
                raise ValueError
            scan.append((h * v if count > 1 else 1, dc_table, ac_table))

        across, down = self.mcus if count > 1 else self.blocks[key]
        total = across * down
        blocks_per_mcu = sum(blocks for blocks, _, _ in scan)
        self.blocks_left -= total * blocks_per_mcu
        if blocks_per_mcu > 10 or self.blocks_left < 0:
            raise ValueError
        masks = None
        if progressive and first:
            if key not in self.nonzero:
                self.nonzero[key] = array("Q", [0]) * total
            masks = self.nonzero[key]

        eob = 0
        restart = 0
        for mcu in range(total):
            if interval and mcu and mcu % interval == 0:
                marker, bits.pos = bits.marker()
                if eob or marker != 0xD0 + restart:
                    raise ValueError
                restart = (restart + 1) % 8
            for blocks, dc_table, ac_table in scan:
                for _ in range(blocks):
                    if not first:
                        # DC predictors affect values, but never the number of bits to consume.
                        bits.bits(1 if high else bits.symbol(dc_table))
                    if last:
                        mask, eob = _jpeg_ac(
                            bits,
                            ac_table,
                            max(first, 1),
                            last,
                            masks[mcu] if masks is not None else 0,
                            eob,
                            progressive=progressive,
                            refine=bool(high),
                        )
                        if masks is not None:
                            masks[mcu] = mask
        if eob:
            raise ValueError
        marker, _ = bits.marker()
        if 0xD0 <= marker <= 0xD7:
            raise ValueError
        return bits.pos

    def complete(self):
        return all(precision[0] >= 0 for precision in self.approximation.values())


def _check_jpeg(data):
    if not data.endswith(b"\xff\xd9"):
        raise ValueError
    pos = 2
    exif = None
    frame = None
    huffman = {}
    quantization = {}
    interval = 0
    pending_tables_before_scan = False
    while pos < len(data):
        marker_start = pos
        marker, pos = _jpeg_marker(data, pos)
        if marker == 0xD9:
            if pending_tables_before_scan or not frame or not frame.complete() or pos != len(data):
                raise ValueError
            # Prevent Pillow from reinterpreting metadata for DPI during open().
            return data[: exif[0]] + data[exif[1] :] if exif else data
        if marker == 1 or 0xD0 <= marker <= 0xD8:
            raise ValueError
        if marker not in (*range(0xC0, 0xD0), 0xDA, 0xDB, 0xDD, *range(0xE0, 0xF0), 0xFE):
            raise ValueError
        length = struct.unpack_from(">H", data, pos)[0]
        end = pos + length
        if length < 2 or end > len(data):
            raise ValueError
        start = pos + 2
        if marker == 0xE1 and data.startswith(b"Exif", start, end):
            if exif or not data.startswith(b"Exif\0\0", start, end):
                raise ValueError
            _check_exif(data[start + 6 : end])
            exif = (marker_start, end)
        elif marker == 0xE2 and data.startswith(b"MPF\0", start, end):
            raise ValueError
        elif marker == 0xC4:
            max_destination = 1 if frame is not None and frame.marker == 0xC0 else 3
            _jpeg_huffman(data[start:end], huffman, max_destination)
            pending_tables_before_scan = True
        elif marker == 0xDB:
            _jpeg_quantization(data[start:end], quantization)
            pending_tables_before_scan = True
        elif marker == 0xDD:
            if length != 4:
                raise ValueError
            interval = int.from_bytes(data[start:end], "big")
            pending_tables_before_scan = True
        elif 0xC0 <= marker <= 0xCF:
            if marker not in (0xC0, 0xC1, 0xC2) or frame is not None:
                raise ValueError
            if marker == 0xC0 and any((selector & 15) >= 2 for selector in huffman):
                raise ValueError
            frame = _JPEGFrame(marker, data[start:end])
        elif marker == 0xDA:
            if frame is None:
                raise ValueError
            end = frame.scan(
                data[start:end], _JPEGEntropy(data, end), huffman, quantization, interval
            )
            pending_tables_before_scan = False
        pos = end
    raise ValueError


def _check_webp(data):
    if int.from_bytes(data[4:8], "little") + 8 != len(data):
        raise ValueError
    _check_size(*_webp_dimensions(data[:30]))
    pos = 12
    while pos < len(data):
        chunk, size = struct.unpack_from("<4sI", data, pos)
        if chunk in (b"ANIM", b"ANMF") or (chunk == b"VP8X" and (size != 10 or data[pos + 8] & 2)):
            raise ValueError
        if chunk == b"EXIF":
            _check_exif(data[pos + 8 : pos + 8 + size].removeprefix(b"Exif\0\0"))
        pos += 8 + size + size % 2
    if pos != len(data):
        raise ValueError


def _image_hash(path):
    try:
        with path.open("rb") as stream:
            data = stream.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise ValueError
        encoded = data
        if data.startswith(b"\xff\xd8"):
            encoded = _check_jpeg(data)
        elif data.startswith(b"\x89PNG\r\n\x1a\n"):
            _check_png(data)
        elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            _check_webp(data)
        else:
            raise ValueError
        with Image.open(BytesIO(encoded), formats=FORMATS) as image:
            if (
                image.format not in FORMATS
                or image.width * image.height > MAX_PIXELS
                or getattr(image, "is_animated", False)
                or getattr(image, "n_frames", 1) != 1
            ):
                raise ValueError
            image.verify()
        with Image.open(BytesIO(encoded), formats=FORMATS) as image:
            image.load()
    except (
        OSError,
        SyntaxError,
        ValueError,
        IndexError,
        EOFError,
        struct.error,
        zlib.error,
        Warning,
        Image.DecompressionBombError,
    ):
        raise ValueError("Unreadable, unsafe or unsupported image") from None
    return hashlib.sha256(data).hexdigest()


def _identifier(value):
    if (
        not isinstance(value, str)
        or not value.strip()
        or value.strip() in {".", ".."}
        or re.search(r"[/\\:\x00-\x1f]", value)
    ):
        raise ValueError("Missing or unsafe label or grouping identifier")
    return value.strip()


def _relative(value):
    if not isinstance(value, str) or not value:
        raise ValueError("Expected a relative POSIX image path")
    parts = value.split("/")
    for part in parts:
        if _identifier(part) != part or part.endswith("."):
            raise ValueError("Invalid relative POSIX image path")
    return PurePosixPath(value)


_VARIANT = re.compile(
    r"(?:[_ -](?:flip(?:ped)?(?:[_ -]?(?:horizontal|vertical|[hv]))?"
    r"|(?:horizontal|vertical|[hv])[_ -]?flip|rot(?:ated?|ation)?(?:[_ -]?\d+(?:[_ -]?deg)?)?"
    r"|aug(?:mented)?|copy|(?:0|90|180|270)[_ -]?deg"
    r"|masked|segmented|gr[ae]yscale|color|final|variant|crop|patch|tile|subimage)"
    r"\d*(?:[_ -]\d+)*|\s*\(\d+\)|\.(?:jpe?g|png|webp))$",
    re.I,
)


def _group_id(value, *, leaf=False):
    value = _identifier(value).casefold()
    if leaf:
        value = _identifier(_original(value))
    token = "".join(c for c in value if c.isalnum())
    if not token or token in {
        "unlabeled",
        "unlabelled",
        "unknown",
        "none",
        "null",
        "na",
        "nan",
        "nil",
        "unspecified",
        "notavailable",
        "notapplicable",
        "missing",
        "tbd",
        "todo",
        "default",
    }:
        raise ValueError("Missing grouping identifier")
    return value


def _original(stem, *, folder=False):
    while match := _VARIANT.search(stem):
        stem = stem[: match.start()]
    # Only folder inference treats a lone trailing index as a view number.
    if folder and (index := re.search(r"_\d+$", stem)):
        prefix = stem[: index.start()]
        if not re.search(r"_\d+$", prefix):
            stem = prefix
    return stem.casefold()


def _directory_row(dataset, path):
    parts = path.parts[:-1]
    if dataset == FIELD:
        if len(parts) != 2:
            raise ValueError("Expected capture session and label")
        session, label = parts
    else:
        folders = [
            p
            for p in parts
            if p.casefold()
            not in {
                "train",
                "test",
                "train_images",
                "test_images",
                "color",
                "grayscale",
                "segmented",
            }
        ]
        if len(folders) != 1:
            raise ValueError("Missing or ambiguous dataset label directory")
        label = folders[0]
    row = {"path": path.as_posix(), "source_label": label}
    row["leaf_id" if dataset == PV else "source_photo_id"] = _original(path.stem, folder=True)
    if dataset == FIELD:
        row["session_id"] = session
    return row


def _walk_error(error):
    raise ValueError("Cannot read the dataset directory") from None


def _directory_rows(dataset, root):
    for folder, dirs, files in os.walk(root, onerror=_walk_error):
        for name in dirs:
            child = Path(folder, name)
            if child.is_symlink() or child.is_junction():
                raise ValueError("Linked dataset directories are not allowed")
        for name in files:
            if name.lower().endswith((".md", ".txt", ".csv", ".json")):
                continue
            path = Path(folder, name).relative_to(root)
            yield _directory_row(dataset, PurePosixPath(path))


def _metadata(dataset, row):
    if row.get("dataset_source", dataset) != dataset:
        raise ValueError("Dataset provenance does not match the selected parser")
    source = _identifier(row.get("source_label"))
    path = _relative(row.get("path"))
    if _key(source) in {"", "unknown", "unlabeled", "unlabelled", "none", "null"}:
        raise ValueError("Missing dataset label")
    index = row.get("class_index")
    if index is not None and type(index) is not int:
        raise ValueError("Invalid canonical class_index")
    label = INDEX[dataset].get(_key(source))
    if "class_index" in row and index != (label["class_index"] if label else None):
        raise ValueError("Invalid canonical class_index")
    reason = None
    if label is None:
        if dataset != DOC:
            raise ValueError("Unknown canonical label")
        reason = "ambiguous_label" if _key(source) in EXCLUDED else "unmapped_label"
    key = "leaf_id" if dataset == PV else "source_photo_id"
    photo = _group_id(row.get(key), leaf=dataset == PV)
    group = _group_id(row.get("session_id")) if dataset == FIELD else photo
    official = row.get("official_partition")
    if official is not None and (
        dataset != PV or not isinstance(official, str) or official not in ("train", "test")
    ):
        raise ValueError("Invalid official partition")
    if dataset == PV:
        folders = {p.casefold().removesuffix("_images") for p in path.parts[:-1]}
        partitions = folders & {"train", "test"}
        if partitions:
            if len(partitions) > 1 or (official is not None and official not in partitions):
                raise ValueError("Ambiguous official partition")
            official = partitions.pop()
    return {
        "dataset_source": dataset,
        "path": path.as_posix(),
        "source_label": source,
        **{
            k: label[k] if label else None
            for k in ("class_index", "crop", "condition", "health_category")
        },
        key: photo,
        **({"session_id": group} if dataset == FIELD else {}),
        "group_id": group,
        "official_partition": official,
        "exclusion_reason": reason,
        # No crop has passed a separate release evaluation in this card.
        "release_eligible": False,
    }


def _parse(dataset, root, rows):
    root = Path(root)
    records = []
    try:
        if not root.is_dir() or root.is_symlink() or root.is_junction():
            raise ValueError("Expected a local dataset directory")
        for row in _directory_rows(dataset, root) if rows is None else rows:
            if not isinstance(row, dict):
                raise ValueError("Loader must supply paths, labels and grouping identifiers")
            record = _metadata(dataset, row)
            file = root
            for part in record["path"].split("/"):
                file /= part
                if file.is_symlink() or file.is_junction():
                    raise ValueError("Linked dataset paths are not allowed")
            if not file.is_file():
                raise ValueError("Missing dataset image")
            if file.stat().st_nlink > 1:
                raise ValueError("Linked dataset paths are not allowed")
            record["sha256"] = _image_hash(file)
            records.append(record)
    except OSError:
        raise ValueError("Could not read the dataset") from None
    if not records:
        raise ValueError("No labelled dataset files found")
    return sorted(records, key=lambda r: r["path"])


def parse_plantvillage(root, *, rows=None):
    return _parse(PV, root, rows)


def parse_plantdoc(root, *, rows=None):
    return _parse(DOC, root, rows)


def parse_paddy_doctor(root, *, rows=None):
    return _parse(PADDY, root, rows)


def parse_field_photos(root, *, rows=None):
    return _parse(FIELD, root, rows)


def _validate_record(record):
    if not isinstance(record, dict) or record.get("dataset_source") not in tuple(SOURCES):
        raise ValueError("Unknown dataset")
    dataset = record["dataset_source"]
    expected = _metadata(dataset, record)
    digest = record.get("sha256")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Invalid SHA-256")
    expected["sha256"] = digest
    if (
        record != expected
        or record["release_eligible"] is not False
        or type(record["class_index"]) is not type(expected["class_index"])
    ):
        raise ValueError("Invalid label, group, path or release eligibility")


def _check_groups(records):
    assignments = {}
    sessions = {}
    originals = {}
    for r in records:
        if r["dataset_source"] == FIELD:
            session = sessions.setdefault(r["source_photo_id"], r["session_id"])
            if session != r["session_id"]:
                raise ValueError("One field photo has conflicting capture sessions")
        if r["dataset_source"] != PV:
            continue
        leaf = r["leaf_id"]
        # Authoritative IDs can distinguish numbered originals, but not named variants.
        stem = _original(PurePosixPath(r["path"]).stem)
        if originals.setdefault(stem, leaf) != leaf:
            raise ValueError("Related PlantVillage views have inconsistent leaf IDs")
        if assignments.setdefault(leaf, r["official_partition"]) != r["official_partition"]:
            raise ValueError("Official test leaf also occurs outside test or lacks an assignment")
    partitions = set(assignments.values())
    if None in partitions and len(partitions) > 1:
        raise ValueError("Incomplete official partition assignments")
    return partitions


def _prepare(records):
    hashes = defaultdict(list)
    paths = set()
    links = defaultdict(list)
    for r in records:
        _validate_record(r)
        path = (r["dataset_source"], r["path"].casefold())
        if path in paths:
            raise ValueError("Duplicate dataset path")
        paths.add(path)
        hashes[r["sha256"]].append(r)
        for key in GROUP_KEYS:
            if key in r:
                links[key, r[key]].append(r)
    partitions = _check_groups(records)
    if not partitions:
        raise ValueError("PlantVillage records required")
    pending = []
    for copies in hashes.values():
        if len(copies) > 1:
            classes = {r["class_index"] for r in copies} - {None}
            reason = "conflicting_labels" if len(classes) > 1 else "duplicate_sha256"
            for r in copies:
                r["exclusion_reason"] = reason
                pending.append(r)
    # All repeated hashes seed the search. Visit each linked group only once.
    while pending:
        row = pending.pop()
        for key in GROUP_KEYS:
            if key in row:
                for related in links.pop((key, row[key]), ()):
                    if not related["exclusion_reason"]:
                        related["exclusion_reason"] = "related_duplicate"
                    pending.append(related)
    return partitions


def _split_groups(records, seed, official):
    grouped = defaultdict(list)
    splits = {name: [] for name in PARTITIONS}
    for record in records:
        if record["official_partition"] == "test":
            splits["test"].append(record)
        else:
            grouped[record["leaf_id"]].append(record)
    strata = defaultdict(list)
    for leaf, group in grouped.items():
        strata[group[0]["class_index"]].append(leaf)

    rng = random.Random(seed)
    for index in sorted(strata):
        leaves = sorted(strata[index])
        rng.shuffle(leaves)
        n = len(leaves)
        if official:
            val, test = int(n / 8 + 0.5), 0
        else:
            # Round the combined holdout once, then balance it between val and test.
            holdout = max(2 if n >= 3 else 0, int(n * 0.30 + 0.5))
            val, test = (holdout + 1) // 2, holdout // 2
        for i, leaf in enumerate(leaves):
            name = "val" if i < val else "test" if i < val + test else "train"
            splits[name].extend(grouped[leaf])
    return splits


def _report(records):
    return {
        "by_class": dict(sorted(Counter(str(r["class_index"]) for r in records).items())),
        "by_crop": dict(sorted(Counter(r["crop"] for r in records).items())),
        "one_sided_crops": _one_sided(records),
        "release_eligible_crops": sorted({r["crop"] for r in records if r["release_eligible"]}),
    }


def _assert_isolation(splits, external_pools):
    if (
        not isinstance(splits, dict)
        or not isinstance(external_pools, dict)
        or set(splits) != set(PARTITIONS)
        or set(external_pools) - set(EXTERNAL)
    ):
        raise ValueError("Invalid split or evaluation pool")
    owners = {}
    hashes = set()
    paths = set()
    leaf_labels = {}
    active = []
    for name, records in {**splits, **external_pools}.items():
        if not isinstance(records, list):
            raise ValueError("Expected a list of records")
        for record in records:
            _validate_record(record)
            active.append(record)
            dataset = record["dataset_source"]
            if dataset != (PV if name in PARTITIONS else name) or record["exclusion_reason"]:
                raise ValueError("Wrong dataset or excluded record in partition")
            official = record["official_partition"]
            if (official == "test" and name != "test") or (official == "train" and name == "test"):
                raise ValueError("Official test assignment changed")
            if dataset == PV:
                label = leaf_labels.setdefault(record["leaf_id"], record["class_index"])
                if label != record["class_index"]:
                    raise ValueError("One PlantVillage leaf has conflicting labels")
            path = (dataset, record["path"].casefold())
            if path in paths:
                raise ValueError("Repeated image path")
            paths.add(path)
            digest = record["sha256"]
            if digest in hashes:
                raise ValueError("SHA-256 leakage")
            hashes.add(digest)
            for key in GROUP_KEYS:
                if key in record:
                    owner = owners.setdefault((key, record[key]), name)
                    if owner != name:
                        raise ValueError(f"{key} leakage across partitions")
    _check_groups(active)


def build_splits(records, *, seed=42):
    """Return the three keyword arguments accepted by verify_no_leakage and write_artifacts."""
    if type(seed) is not int:
        raise ValueError("Expected an integer seed")
    rows = [dict(r) if isinstance(r, dict) else r for r in records]
    partitions = _prepare(rows)
    rows.sort(key=lambda r: (r["dataset_source"], r["path"]))
    datasets = {name: [] for name in SOURCES}
    quarantine = []
    for row in rows:
        if row["exclusion_reason"]:
            quarantine.append(row)
        else:
            datasets[row["dataset_source"]].append(row)
    splits = _split_groups(datasets[PV], seed, official=None not in partitions)
    external = {name: datasets[name] for name in EXTERNAL}
    _assert_isolation(splits, external)
    pools = {**splits, **external}
    manifest = {
        "seed": seed,
        "official_test": "test" in partitions,
        "sources": {
            name: {
                "reference": url,
                "licence": "Review licence and redistribution rights before sharing",
                "grouping_key": "leaf_id"
                if name == PV
                else "session_id"
                if name == FIELD
                else "source_photo_id",
            }
            for name, url in SOURCES.items()
        },
        "contract": deepcopy(CONTRACT),
        "datasets": {name: _report(records) for name, records in datasets.items()},
        "partitions": {name: _report(records) for name, records in pools.items()},
        "quarantine": quarantine,
        "records": [dict(r, partition=name) for name, group in pools.items() for r in group],
    }
    return {"splits": splits, "external_pools": external, "manifest": manifest}


def _same_json(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _same_json(actual[key], value) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _same_json(a, b) for a, b in zip(actual, expected, strict=True)
        )
    return actual == expected


_OMITTED = object()


def verify_no_leakage(splits, manifest=_OMITTED, external_pools=_OMITTED):
    """Check isolation independently, then replay the manifest to validate all assignments."""
    external = {name: [] for name in EXTERNAL} if external_pools is _OMITTED else external_pools
    _assert_isolation(splits, external)
    if manifest is _OMITTED:
        return
    if not isinstance(manifest, Mapping):
        raise ValueError("Malformed dataset manifest")
    manifest = dict(manifest)
    try:
        _label_index(manifest["contract"])
        inputs = []
        for row in manifest["records"] + manifest["quarantine"]:
            original = dict(row)
            original.pop("partition", None)
            original["exclusion_reason"] = _metadata(row["dataset_source"], row)["exclusion_reason"]
            inputs.append(original)
        expected = build_splits(inputs, seed=manifest["seed"])
    except KeyError, TypeError, AttributeError:
        raise ValueError("Malformed dataset manifest") from None
    if (
        not _same_json(manifest, expected["manifest"])
        or splits != expected["splits"]
        or external != expected["external_pools"]
    ):
        raise ValueError("Manifest, label contract or partition assignment mismatch")


def write_artifacts(output, *, splits, manifest, external_pools):
    """Write verified metadata to a new directory. Never overwrite an existing run."""
    verify_no_leakage(splits, manifest, external_pools)
    artifacts = {
        "manifest.json": dict(manifest),
        "splits.json": {
            "splits": splits,
            "external_pools": external_pools,
            "sources": manifest["sources"],
            "partitions": manifest["partitions"],
        },
    }
    try:
        directory = Path(output)
        directory.mkdir(parents=True)
        for name, value in artifacts.items():
            with (directory / name).open("x", encoding="utf-8", newline="\n") as stream:
                json.dump(value, stream, sort_keys=True, ensure_ascii=False, indent=2)
                stream.write("\n")
    except OSError:
        raise ValueError("Cannot create a new dataset output directory") from None

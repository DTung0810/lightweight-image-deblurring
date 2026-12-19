"""Manifest identity, canonical byte representation and integrity checks."""

import hashlib
import json
import re
import unicodedata
from pathlib import Path, PurePosixPath

from deblur.io import atomic_bytes, canonical_bytes, file_hash, read_json, within

MANIFEST_NAMES = ("gopro_train", "gopro_test", "hide_test")
COUNTS = dict(zip(MANIFEST_NAMES, (2103, 1111, 2025)))
DEFAULT_ROOT = Path("data/manifests")
REQUIRED = {
    "dataset",
    "split",
    "sample_id",
    "sequence_id",
    "blur_variant",
    "blur_relative_path",
    "sharp_relative_path",
    "blur_sha256",
    "sharp_sha256",
    "width",
    "height",
    "bit_depth",
    "decoded_channels",
    "decoder",
    "decoder_version",
    "decode_policy_id",
    "scaling_policy_id",
}


def logical_path(relative):
    if not isinstance(relative, str) or re.search(r"[\\|\x00\r\n:]", relative):
        raise ValueError(f"Invalid relative path: {relative!r}")
    if any(part in ("", ".", "..") for part in relative.split("/")):
        raise ValueError(f"Invalid relative path: {relative!r}")
    return unicodedata.normalize("NFC", PurePosixPath(relative).as_posix())


def record_id(dataset, split, sharp_path):
    return f"{dataset}/{split}/{logical_path(sharp_path)}"


def split_root(machine, name):
    dataset, split = name.split("_", 1)
    root = Path(machine["paths"][f"{dataset}_root"])
    return root / split if dataset == "gopro" else root


def validate_record(record, name):
    dataset, split = name.split("_", 1)
    if not isinstance(record, dict) or not REQUIRED <= record.keys():
        raise ValueError(f"Incomplete record in {name}")
    if (record["dataset"], record["split"]) != (dataset, split):
        raise ValueError(f"Wrong dataset/split in {name}")
    if record["blur_variant"] != (
        "blur_gamma" if dataset == "gopro" else "hide_original"
    ):
        raise ValueError("Manifest blur variant does not match recipe")
    sharp = record["sharp_relative_path"]
    storage = record.get("sharp_storage_relative_path", sharp)
    if logical_path(storage) != sharp or record["sample_id"] != record_id(
        dataset, split, sharp
    ):
        raise ValueError(f"Invalid sample identity: {record['sample_id']}")
    logical_path(record["blur_relative_path"])
    for key in ("blur_sha256", "sharp_sha256"):
        if not isinstance(record[key], str) or not re.fullmatch(
            r"[a-f0-9]{64}", record[key]
        ):
            raise ValueError(f"Invalid {key} for {record['sample_id']}")
    for key in ("width", "height"):
        if type(record[key]) is not int or record[key] <= 0:
            raise ValueError(f"Invalid {key} for {record['sample_id']}")
    if (
        record["bit_depth"],
        record["decoded_channels"],
        record["decoder"],
        record["decoder_version"],
        record["decode_policy_id"],
        record["scaling_policy_id"],
    ) != (8, 3, "Pillow", "11.3.0", "png_rgb8_v1", "uint8_fp32_div255_v1"):
        raise ValueError("Manifest decode policy differs from recipe")
    if split == "train" and min(record["width"], record["height"]) < 256:
        raise ValueError(f"Training crop exceeds image size: {record['sample_id']}")


def manifest_bytes(records, name):
    ordered = sorted(records, key=lambda record: record["sample_id"].encode("utf-8"))
    ids = set()
    for record in ordered:
        validate_record(record, name)
        identity = record["sample_id"]
        if identity in ids:
            raise ValueError(f"Duplicate sample id: {identity}")
        ids.add(identity)
    return b"".join(canonical_bytes(record) + b"\n" for record in ordered)


def read_manifest(directory, name):
    directory = Path(directory)
    index = read_json(directory / "manifest_index.json")
    entry = index["manifests"][name]
    path = directory / f"{name}.jsonl"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError(f"Manifest hash mismatch: {path}")
    records = [json.loads(line) for line in raw.splitlines()]
    if len(records) != entry["count"] or len(records) != COUNTS[name]:
        raise ValueError(f"Manifest count mismatch: {path}")
    if raw != manifest_bytes(records, name):
        raise ValueError(f"Noncanonical manifest: {path}")
    return records, entry["sha256"]


def write_manifest(directory, name, records):
    if len(records) != COUNTS[name]:
        raise ValueError(f"{name}: expected {COUNTS[name]} pairs, found {len(records)}")
    path = Path(directory) / f"{name}.jsonl"
    atomic_bytes(path, manifest_bytes(records, name))
    return {
        "count": len(records),
        "sha256": file_hash(path),
        "filename": path.name,
        "blur_variant": records[0]["blur_variant"],
        "dataset_version": "GOPRO_Large" if name.startswith("gopro") else "HIDE",
    }


def image_paths(root, record):
    sharp = record.get("sharp_storage_relative_path", record["sharp_relative_path"])
    return within(root, record["blur_relative_path"]), within(root, sharp)


def verify_images(root, records):
    for record in records:
        for path, key in zip(
            image_paths(root, record), ("blur_sha256", "sharp_sha256")
        ):
            if file_hash(path) != record[key]:
                raise ValueError(f"Image hash mismatch: {record['sample_id']} ({path})")

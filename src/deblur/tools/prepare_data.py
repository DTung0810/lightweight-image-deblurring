"""Inspect the supplied layouts and publish audited raw-image manifests."""

import hashlib
import struct
from pathlib import Path

from PIL import Image, __version__ as pillow_version

from deblur.config import resolve_recipe
from deblur.data.manifest import (
    COUNTS,
    DEFAULT_ROOT,
    logical_path,
    record_id,
    split_root,
    write_manifest,
)
from deblur.io import file_hash, publication_lock, read_json, utc_now, write_json

SOURCES = {
    "gopro": "https://seungjunnah.github.io/Datasets/gopro.html",
    "hide": "https://github.com/joanshen0508/HA_deblur",
}


def _png(path):
    with path.open("rb") as stream:
        header = stream.read(29)
    if (
        len(header) != 29
        or header[:8] != b"\x89PNG\r\n\x1a\n"
        or header[12:16] != b"IHDR"
    ):
        raise ValueError(f"Invalid PNG header: {path}")
    width, height, depth = struct.unpack(">IIB", header[16:25])
    if depth != 8:
        raise ValueError(f"Expected 8-bit PNG: {path}")
    with Image.open(path) as image:
        if image.format != "PNG" or image.size != (width, height):
            raise ValueError(f"Inconsistent PNG dimensions: {path}")
        image.verify()
    with Image.open(path) as image:
        decoded_hash = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
    return width, height, depth, file_hash(path), decoded_hash


def _pair(root, blur, sharp, dataset, split, variant, sequence, subset=None):
    width, height, depth, blur_hash, blur_decoded = _png(blur)
    sw, sh, sd, sharp_hash, sharp_decoded = _png(sharp)
    if (width, height, depth) != (sw, sh, sd):
        raise ValueError(f"Paired PNG shapes differ: {blur} and {sharp}")
    if split == "train" and min(width, height) < 256:
        raise ValueError(f"Image too small for crop: {blur}")
    storage = sharp.relative_to(root).as_posix()
    relative = logical_path(storage)
    record = {
        "dataset": dataset,
        "split": split,
        "sample_id": record_id(dataset, split, relative),
        "sequence_id": sequence,
        "blur_variant": variant,
        "blur_relative_path": blur.relative_to(root).as_posix(),
        "sharp_relative_path": relative,
        "blur_sha256": blur_hash,
        "sharp_sha256": sharp_hash,
        "blur_decoded_sha256": blur_decoded,
        "sharp_decoded_sha256": sharp_decoded,
        "width": width,
        "height": height,
        "bit_depth": depth,
        "decoded_channels": 3,
        "decoder": "Pillow",
        "decoder_version": pillow_version,
        "decode_policy_id": "png_rgb8_v1",
        "scaling_policy_id": "uint8_fp32_div255_v1",
    }
    if storage != relative:
        record["sharp_storage_relative_path"] = storage
    if subset:
        record["subset"] = subset
    return record


def _gopro_pairs(root, split, spec, errors):
    for sequence in sorted(path for path in root.iterdir() if path.is_dir()):
        blur = {p.name: p for p in (sequence / spec["blur_variant"]).glob("*.png")}
        sharp = {p.name: p for p in (sequence / spec["sharp_directory"]).glob("*.png")}
        if not blur and not sharp:
            errors.append(f"Empty or missing GoPro sequence: {sequence}")
        for filename in sorted(blur.keys() ^ sharp.keys()):
            errors.append(f"Missing pair: GoPro {split}/{sequence.name}/{filename}")
        for filename in sorted(blur.keys() & sharp.keys()):
            yield blur[filename], sharp[filename], sequence.name, None


def _verify_list(file, names, errors):
    if file.exists():
        entries = file.read_text(encoding="utf-8-sig").splitlines()
        entries = [entry.strip() for entry in entries if entry.strip()]
        if len(set(entries)) != len(entries) or set(entries) != names:
            errors.append(f"HIDE filename list disagrees with paths: {file}")


def _hide_pairs(root, spec, errors):
    test = root / spec["test_split"]
    seen = set()
    for subdirectory, annotation in zip(
        spec["test_directories"], ("near.txt", "far.txt")
    ):
        images = sorted((test / subdirectory).glob("*.png"))
        names = {image.name for image in images}
        _verify_list(test / annotation, names, errors)
        for blur in images:
            if blur.name in seen:
                errors.append(f"Duplicate HIDE test basename: {blur.name}")
                continue
            seen.add(blur.name)
            sharp = root / spec["sharp_directory"] / blur.name
            if not sharp.is_file():
                errors.append(f"Missing HIDE GT: {sharp}")
                continue
            yield blur, sharp, None, subdirectory
    _verify_list(root / "test.txt", seen, errors)
    overlap = seen & {p.name for p in (root / "train").glob("*.png")}
    errors.extend(
        f"HIDE train/test basename overlap: {name}" for name in sorted(overlap)
    )


def prepare_data(machine, dataset, directory=DEFAULT_ROOT):
    if pillow_version != "11.3.0":
        raise ValueError(f"Audit requires Pillow 11.3.0, got {pillow_version}")
    spec = resolve_recipe("baseline", "formal")["data"][dataset]
    names = ("gopro_train", "gopro_test") if dataset == "gopro" else ("hide_test",)
    errors, manifests = [], {}
    for name in names:
        root = split_root(machine, name)
        _, split = name.split("_")
        paths = (
            _gopro_pairs(root, split, spec, errors)
            if dataset == "gopro"
            else _hide_pairs(root, spec, errors)
        )
        records = []
        try:
            for blur, sharp, sequence, subset in paths:
                try:
                    records.append(
                        _pair(
                            root,
                            blur,
                            sharp,
                            dataset,
                            split,
                            spec["blur_variant"],
                            sequence,
                            subset,
                        )
                    )
                except (OSError, ValueError, SyntaxError) as error:
                    errors.append(f"{blur}: {error}")
        except OSError as error:
            errors.append(str(error))
        manifests[name] = records
        if len(records) != COUNTS[name]:
            errors.append(f"{name}: expected {COUNTS[name]}, got {len(records)}")
        if len({row["sample_id"] for row in records}) != len(records):
            errors.append(f"{name}: duplicate sample IDs")
    if dataset == "gopro":

        def identities(name, field):
            return {record[field] for record in manifests[name]}

        for field in (
            "sharp_relative_path",
            "sharp_sha256",
            "blur_sha256",
            "sharp_decoded_sha256",
            "blur_decoded_sha256",
        ):
            common = identities(names[0], field) & identities(names[1], field)
            if common:
                errors.append(f"GoPro split overlap: {len(common)} entries for {field}")
    directory = Path(directory)
    with publication_lock(directory / ".publish.lock"):
        return _publish(directory, dataset, names, manifests, errors)


def _publish(directory, dataset, names, manifests, errors):
    audit_path = directory / "audit_report.json"
    audit = (
        read_json(audit_path)
        if audit_path.exists()
        else {"schema": "data_audit_v1", "datasets": {}}
    )
    result = {
        "status": "FAIL" if errors else "PASS",
        "errors": errors,
        "created_at_utc": utc_now(),
        "counts": {name: len(records) for name, records in manifests.items()},
    }
    if errors:
        audit["datasets"][dataset] = result
        write_json(audit_path, audit)
        raise ValueError(f"Dataset audit failed. See {audit_path}")
    index_path = directory / "manifest_index.json"
    index = (
        read_json(index_path)
        if index_path.exists()
        else {"schema": "manifest_index_v1", "manifests": {}}
    )
    registry_path = directory.parent / "downloads" / "registry.json"
    registry = (
        read_json(registry_path)
        if registry_path.exists()
        else {"schema": "download_registry_v1", "datasets": {}}
    )
    layout = (
        "{train,test}/<sequence>/{blur_gamma,sharp}/*.png"
        if dataset == "gopro"
        else "test/{test-close-ups,test-long-shot}/*.png + GT/*.png"
    )
    provenance = registry["datasets"].setdefault(
        dataset,
        {
            "source_url": SOURCES[dataset],
            "download_date": None,
            "archive_name": None,
            "archive_sha256": None,
            "origin": "existing_extracted_dataset",
        },
    )
    provenance["observed_layout"] = layout
    for name, records in manifests.items():
        index["manifests"][name] = write_manifest(directory, name, records) | {
            "provenance": provenance
        }
    result["manifest_hashes"] = {
        name: index["manifests"][name]["sha256"] for name in names
    }
    audit["datasets"][dataset] = result
    write_json(registry_path, registry)
    write_json(audit_path, audit)
    write_json(index_path, index)
    return index_path

import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from deblur.data.dataset import PairedDataset
from deblur.data.manifest import manifest_bytes, record_id
from deblur.data.sampler import EpochBatchSampler, epoch_permutation
from deblur.data.transforms import crop_position, rng_seed
from deblur.io import write_json


def _record(name):
    relative = f"sequence/sharp/{name}.png"
    return {
        "dataset": "gopro",
        "split": "train",
        "sample_id": record_id("gopro", "train", relative),
        "sequence_id": "sequence",
        "blur_variant": "blur_gamma",
        "blur_relative_path": f"sequence/blur_gamma/{name}.png",
        "sharp_relative_path": relative,
        "width": 268,
        "height": 263,
        "bit_depth": 8,
        "decoded_channels": 3,
        "decoder": "Pillow",
        "decoder_version": "11.3.0",
        "decode_policy_id": "png_rgb8_v1",
        "scaling_policy_id": "uint8_fp32_div255_v1",
        "blur_sha256": "a" * 64,
        "sharp_sha256": "b" * 64,
    }


def test_nfc_paths_and_manifest_identity():
    assert record_id("gopro", "train", "seq/sharp/Cafe\u0301.png").endswith("Café.png")
    for entry in ("/file.png", "../file.png", "s//x", "d\\x", "k|x", "x\n", "C:/x"):
        with pytest.raises(ValueError):
            record_id("gopro", "train", entry)
    first, second = _record("b"), _record("a")
    raw = manifest_bytes([first, second], "gopro_train")
    assert raw.endswith(b"\n")
    assert raw == manifest_bytes([second, first], "gopro_train")
    with pytest.raises(ValueError, match="Duplicate"):
        manifest_bytes([first, first], "gopro_train")
    with pytest.raises(ValueError, match="identity"):
        manifest_bytes([first | {"sample_id": "forged"}], "gopro_train")


def _fixture(tmp_path):
    indices = np.indices((263, 268, 3))
    base = (indices[0] + indices[1] * 7 + indices[2] * 11).astype(np.uint8)
    records = []
    for number in range(7):
        record = _record(f"{number:06d}")
        for key in ("blur_relative_path", "sharp_relative_path"):
            path = tmp_path / record[key]
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(base + number).save(path)
        records.append(record)
    return records


def test_order_crop_and_worker_resume(tmp_path):
    records = _fixture(tmp_path)
    permutation = epoch_permutation(0, len(records))
    dataset = PairedDataset(tmp_path, records, epoch=0)

    def read(workers, cursor):
        sampler = EpochBatchSampler(permutation, cursor, 4)
        return list(
            DataLoader(
                dataset,
                batch_sampler=sampler,
                num_workers=workers,
                generator=torch.Generator().manual_seed(7),
            )
        )

    continuous = read(0, 0)
    resumed = read(4, 4)
    assert [item[0].shape[0] for item in continuous] == [4, 3]
    assert len(resumed) == 1 and resumed[0][2] == continuous[1][2]
    torch.testing.assert_close(resumed[0][0], continuous[1][0], rtol=0, atol=0)
    assert torch.equal(resumed[0][0], resumed[0][1])


def test_crop_draw_order_and_rng_evidence(request):
    sample = "gopro/train/GOPR0372_07_00/sharp/000146.png"
    cases = []
    for epoch in (0, 17, 2999):
        for key in (
            f"deblur-shuffle-v1|100|{epoch}",
            f"deblur-crop-v1|100|{epoch}|{sample}",
        ):
            # Check the fixed v1 domain independently of the configured stream ID.
            payload = bytes.fromhex("6469636f6e6174") + key.removeprefix(
                "deblur"
            ).encode("utf-8")
            raw = hashlib.sha256(payload).digest()
            seed = int.from_bytes(raw[:16], byteorder="little")
            assert rng_seed(key) == (raw.hex(), seed)
            rng = np.random.Generator(np.random.PCG64(seed))
            item = {"key": key, "digest": raw.hex(), "seed128": seed, "epoch": epoch}
            if key.startswith("deblur-crop"):
                expected = [
                    int(rng.integers(0, size, dtype=np.int64)) for size in (465, 1025)
                ]
                assert list(crop_position(epoch, sample, 720, 1280)) == expected
                item.update(crop=expected, image_hw=[720, 1280], sample_id=sample)
            else:
                expected = rng.permutation(2103)
                assert np.array_equal(epoch_permutation(epoch, 2103), expected)
                item["permutation"] = expected.tolist()
            cases.append(item)
    if request.config.getoption("--gate-evidence"):
        write_json(
            Path("audit/rng_seed_vectors_v3_1.json"),
            {
                "vectors": cases,
                "numpy_version": np.__version__,
                "status": "PASS",
            },
        )

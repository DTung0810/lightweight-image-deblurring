import hashlib

import numpy as np
from torch.nn import functional as F

from deblur import V1_DOMAIN


def rng_seed(key):
    payload = key.encode("utf-8")
    if key.startswith(("deblur-shuffle-v1|", "deblur-crop-v1|")):
        payload = V1_DOMAIN + payload[len(b"deblur") :]
    digest = hashlib.sha256(payload).digest()
    return digest.hex(), int.from_bytes(digest[:16], "little", signed=False)


def rng_for(key):
    return np.random.Generator(np.random.PCG64(rng_seed(key)[1]))


def crop_position(epoch, sample_id, height, width, seed=100, size=256):
    if min(height, width) < size:
        raise ValueError(f"Image is too small for crop: {sample_id}")
    rng = rng_for(f"deblur-crop-v1|{seed}|{epoch}|{sample_id}")
    top = int(rng.integers(0, height - size + 1, dtype=np.int64, endpoint=False))
    left = int(rng.integers(0, width - size + 1, dtype=np.int64, endpoint=False))
    return top, left


def inference_pad(image):
    height, width = image.shape[-2:]
    bottom, right = (-height) % 4, (-width) % 4
    if bottom >= height or right >= width:
        raise ValueError(f"Unsupported reflection padding for {height}×{width}")
    return (
        F.pad(image, (0, right, 0, bottom), mode="reflect")
        if bottom or right
        else image
    )

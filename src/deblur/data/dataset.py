import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from deblur.data.manifest import image_paths
from deblur.data.transforms import crop_position


def _read_rgb(path, expected_size, box):
    with Image.open(path) as image:
        if image.format != "PNG" or image.size != expected_size:
            raise ValueError(f"Image metadata differs from manifest: {path}")
        if image.mode != "RGB":
            image = image.convert("RGB")
        if box is not None:
            image = image.crop(box)
        pixels = np.array(image, dtype=np.uint8, copy=True)
    return torch.from_numpy(pixels).permute(2, 0, 1).contiguous().float().div_(255)


class PairedDataset(Dataset):
    def __init__(self, root, records, epoch=None, seed=100, crop_size=256):
        self.root = root
        self.records = records
        self.epoch = epoch
        self.seed = seed
        self.crop_size = crop_size

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        size = record["width"], record["height"]
        box = None
        if self.epoch is not None:
            top, left = crop_position(
                self.epoch,
                record["sample_id"],
                size[1],
                size[0],
                self.seed,
                self.crop_size,
            )
            box = (left, top, left + self.crop_size, top + self.crop_size)
        paths = image_paths(self.root, record)
        blur, sharp = (_read_rgb(path, size, box) for path in paths)
        return blur, sharp, record["sample_id"]

import numpy as np

from deblur.data.transforms import rng_for


def epoch_permutation(epoch, count, seed=100):
    rng = rng_for(f"deblur-shuffle-v1|{seed}|{epoch}")
    return rng.permutation(count).astype(np.int64, copy=False)


class EpochBatchSampler:
    def __init__(self, permutation, cursor, batch_size):
        self.permutation = permutation
        self.cursor = cursor
        self.batch_size = batch_size
        if not 0 <= cursor <= len(permutation):
            raise ValueError("Invalid committed sample cursor")
        if cursor != len(permutation) and cursor % batch_size:
            raise ValueError("Cursor does not end at an optimizer batch boundary")

    def __iter__(self):
        for start in range(self.cursor, len(self.permutation), self.batch_size):
            yield self.permutation[start : start + self.batch_size].tolist()

    def __len__(self):
        return (
            len(self.permutation) - self.cursor + self.batch_size - 1
        ) // self.batch_size

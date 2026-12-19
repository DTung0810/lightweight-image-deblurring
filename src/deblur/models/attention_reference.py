"""Scalar neighborhood oracle for small fixtures, independent of the production indexes."""

import torch


def _window(length, query, dilation):
    lattice = tuple(range(query % dilation, length, dilation))
    center = lattice.index(query)
    left = max(0, min(center - 1, len(lattice) - 3))
    return lattice[left : left + 3]


def reference_attention(q, k, v, rpb, dilation):
    _, _, height, width, channels = q.shape
    if min(height, width) < 3 * dilation:
        raise ValueError("Oracle expects padded Q/K/V")
    rows = []
    for y in range(height):
        columns = []
        for x in range(width):
            query = q[:, :, y, x, :] * channels**-0.5
            scores, values = [], []
            for iy in _window(height, y, dilation):
                for ix in _window(width, x, dilation):
                    bias = rpb[:, 2 + (iy - y) // dilation, 2 + (ix - x) // dilation]
                    scores.append((query * k[:, :, iy, ix, :]).sum(-1) + bias)
                    values.append(v[:, :, iy, ix, :])
            probability = torch.stack(scores, dim=-1).softmax(-1)
            columns.append(
                (probability.unsqueeze(-1) * torch.stack(values, dim=-2)).sum(-2)
            )
        rows.append(torch.stack(columns, dim=2))
    return torch.stack(rows, dim=2)

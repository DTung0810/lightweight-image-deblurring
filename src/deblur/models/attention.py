"""Fused CUDA 3×3 neighborhood attention and its eager CPU reference."""

from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

BACKEND = "triton_fused_rpb@2"


def axis_indices(length, dilation, device=None):
    index = torch.arange(length, device=device)
    residue = index % dilation
    position = index // dilation
    available = (length - 1 - residue) // dilation + 1
    start = torch.minimum((position - 1).clamp_min(0), available - 3)
    offsets = torch.arange(3, device=device)
    keys = residue[:, None] + dilation * (start[:, None] + offsets)
    bias_indices = 2 + start[:, None] - position[:, None] + offsets
    return keys, bias_indices


@lru_cache(maxsize=12)
def neighborhood_indices(height, width, dilation, device):
    rows, row_bias = axis_indices(height, dilation, device)
    cols, col_bias = axis_indices(width, dilation, device)
    keys = rows[:, None, :, None] * width + cols[None, :, None, :]
    biases = row_bias[:, None, :, None] * 5 + col_bias[None, :, None, :]
    return keys.reshape(-1), biases.reshape(-1)


def neighborhood_attention(q, k, v, rpb, dilation):
    _, _, height, width, head_dim = q.shape
    if min(height, width) < 3 * dilation:
        raise ValueError("Neighborhood dimensions must cover 3 × dilation")
    if q.is_cuda:
        from deblur.models.attention_triton import fused_neighborhood_attention

        if head_dim != 16 or any(
            tensor.dtype != torch.float32 for tensor in (q, k, v, rpb)
        ):
            raise ValueError(
                "Fused CUDA attention requires FP32 and 16 channels per head"
            )
        return fused_neighborhood_attention(q, k, v, rpb, dilation)
    return _eager_neighborhood_attention(q, k, v, rpb, dilation)


def _eager_neighborhood_attention(q, k, v, rpb, dilation):
    batch, heads, height, width, head_dim = q.shape
    keys, biases = neighborhood_indices(height, width, dilation, q.device)
    size = height * width
    selected_keys = k.reshape(batch, heads, size, head_dim).index_select(2, keys)
    selected_keys = selected_keys.reshape(batch, heads, size, 9, head_dim)
    queries = (q.reshape(batch, heads, size, head_dim) * head_dim**-0.5).unsqueeze(-2)
    logits = (queries @ selected_keys.transpose(-1, -2)).squeeze(-2)
    relative = rpb.reshape(heads, 25).index_select(1, biases).reshape(heads, size, 9)
    weights = (logits + relative).softmax(dim=-1)
    selected_values = v.reshape(batch, heads, size, head_dim).index_select(2, keys)
    selected_values = selected_values.reshape(batch, heads, size, 9, head_dim)
    output = (weights.unsqueeze(-2) @ selected_values).squeeze(-2)
    return output.reshape(batch, heads, height, width, head_dim)


class NeighborhoodAttention(nn.Module):
    def __init__(self, channels, heads, dilation):
        super().__init__()
        if channels // heads != 16 or channels % heads or dilation < 1:
            raise ValueError("Invalid attention head width or dilation")
        self.heads = heads
        self.dilation = dilation
        self.qkv = nn.Linear(channels, 3 * channels, bias=True)
        self.rpb = nn.Parameter(torch.empty(heads, 5, 5))
        nn.init.trunc_normal_(self.rpb, mean=0, std=0.02, a=-2, b=2)
        self.projection = nn.Linear(channels, channels, bias=True)

    def forward(self, x):
        batch, height, width, channels = x.shape
        minimum = 3 * self.dilation
        if height < minimum or width < minimum:
            x = F.pad(
                x, (0, 0, 0, max(0, minimum - width), 0, max(0, minimum - height))
            )
        padded_height, padded_width = x.shape[1:3]
        qkv = self.qkv(x).reshape(batch, padded_height, padded_width, 3, self.heads, 16)
        if qkv.is_cuda:
            from deblur.models.attention_triton import packed_neighborhood_attention

            output = packed_neighborhood_attention(qkv, self.rpb, self.dilation)
        else:
            q, k, v = qkv.permute(3, 0, 4, 1, 2, 5).unbind(0)
            output = neighborhood_attention(q, k, v, self.rpb, self.dilation)
            output = output.permute(0, 2, 3, 1, 4)
        output = output.reshape(batch, padded_height, padded_width, channels)
        return self.projection(output[:, :height, :width, :])

"""FP32 3×3 neighborhood attention with fixed-order gradient reductions."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _window(position, length: tl.constexpr, dilation: tl.constexpr):
    phase = position % dilation
    center = position // dilation
    count = (length - 1 - phase) // dilation + 1
    start = tl.minimum(tl.maximum(center - 1, 0), count - 3)
    return phase, center, start


@triton.jit
def _neighbors(
    query, lane, height: tl.constexpr, width: tl.constexpr, dilation: tl.constexpr
):
    row_phase, row, row_start = _window(query // width, height, dilation)
    col_phase, col, col_start = _window(query % width, width, dilation)
    neighbor_row = row_phase[:, None] + dilation * (
        row_start[:, None] + lane[None, :] // 3
    )
    neighbor_col = col_phase[:, None] + dilation * (
        col_start[:, None] + lane[None, :] % 3
    )
    bias_row = 2 + row_start[:, None] - row[:, None] + lane[None, :] // 3
    bias_col = 2 + col_start[:, None] - col[:, None] + lane[None, :] % 3
    return neighbor_row * width + neighbor_col, bias_row * 5 + bias_col


@triton.jit
def _value_offset(
    bh, pixel, channel, size: tl.constexpr, heads: tl.constexpr, parts: tl.constexpr
):
    batch, head = bh // heads, bh % heads
    return ((batch * size + pixel) * (parts * heads) + head) * 16 + channel


@triton.jit
def _forward(
    QKV,
    Bias,
    Output,
    Probability,
    H: tl.constexpr,
    W: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    SAVE: tl.constexpr,
):
    size = H * W
    bh = tl.program_id(1)
    query = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    lane = tl.arange(0, 16)
    channel = tl.arange(0, 16)
    key, relative = _neighbors(query, lane, H, W, D)
    valid = (query[:, None] < size) & (lane[None, :] < 9)
    q_offset = _value_offset(bh, query[:, None], channel[None, :], size, HEADS, 3)
    kv_offset = _value_offset(
        bh, key[:, :, None], channel[None, None, :], size, HEADS, 3
    )
    q = tl.load(QKV + q_offset, query[:, None] < size, other=0) * 0.25
    k = tl.load(QKV + kv_offset + HEADS * 16, valid[:, :, None], other=0)
    bias = tl.load(Bias + (bh % HEADS) * 25 + relative, valid, other=0)
    score = tl.where(
        lane[None, :] < 9, tl.sum(q[:, None, :] * k, 2) + bias, -float("inf")
    )
    weights = tl.exp(score - tl.max(score, 1)[:, None])
    weights = weights / tl.sum(weights, 1)[:, None]
    v = tl.load(QKV + kv_offset + HEADS * 32, valid[:, :, None], other=0)
    output = tl.sum(weights[:, :, None] * v, 1)
    o_offset = _value_offset(bh, query[:, None], channel[None, :], size, HEADS, 1)
    tl.store(Output + o_offset, output, query[:, None] < size)
    if SAVE:
        p_offset = (bh * size + query[:, None]) * 9 + lane[None, :]
        tl.store(Probability + p_offset, weights, valid)


@triton.jit
def _query_gradient(
    QKV,
    Output,
    Probability,
    Grad,
    DQKV,
    DScore,
    H: tl.constexpr,
    W: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    size = H * W
    bh = tl.program_id(1)
    query = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    lane = tl.arange(0, 16)
    channel = tl.arange(0, 16)
    key, _ = _neighbors(query, lane, H, W, D)
    valid = (query[:, None] < size) & (lane[None, :] < 9)
    o_offset = _value_offset(bh, query[:, None], channel[None, :], size, HEADS, 1)
    kv_offset = _value_offset(
        bh, key[:, :, None], channel[None, None, :], size, HEADS, 3
    )
    p_offset = (bh * size + query[:, None]) * 9 + lane[None, :]
    grad = tl.load(Grad + o_offset, query[:, None] < size, other=0)
    output = tl.load(Output + o_offset, query[:, None] < size, other=0)
    prob = tl.load(Probability + p_offset, valid, other=0)
    v = tl.load(QKV + kv_offset + HEADS * 32, valid[:, :, None], other=0)
    k = tl.load(QKV + kv_offset + HEADS * 16, valid[:, :, None], other=0)
    # Softmax Jacobian applied to dV-weight, using dOutput · Output for its mean.
    ds = prob * (tl.sum(grad[:, None, :] * v, 2) - tl.sum(grad * output, 1)[:, None])
    dq = 0.25 * tl.sum(ds[:, :, None] * k, 1)
    q_offset = _value_offset(bh, query[:, None], channel[None, :], size, HEADS, 3)
    tl.store(DQKV + q_offset, dq, query[:, None] < size)
    tl.store(DScore + p_offset, ds, valid)


@triton.jit
def _bias_gradient(
    DScore,
    Part,
    H: tl.constexpr,
    W: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    TILES: tl.constexpr,
):
    size = H * W
    tile, bh, bucket = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    query = tile * BLOCK + tl.arange(0, BLOCK)
    _, row, row_start = _window(query // W, H, D)
    _, col, col_start = _window(query % W, W, D)
    # A query contributes at most one of its nine scores to this RPB bucket.
    lane_row = bucket // 5 - (2 + row_start - row)
    lane_col = bucket % 5 - (2 + col_start - col)
    valid = (
        (query < size)
        & (lane_row >= 0)
        & (lane_row < 3)
        & (lane_col >= 0)
        & (lane_col < 3)
    )
    offset = (bh * size + query) * 9 + lane_row * 3 + lane_col
    contribution = tl.load(DScore + offset, valid, other=0)
    tl.store(Part + (bh * 25 + bucket) * TILES + tile, tl.sum(contribution, 0))


@triton.jit
def _reverse_axis(position, offset, length: tl.constexpr, dilation: tl.constexpr):
    phase = position % dilation
    key = position // dilation
    count = (length - 1 - phase) // dilation + 1
    query = key[:, None] + offset[None, :]
    start = tl.minimum(tl.maximum(query - 1, 0), count[:, None] - 3)
    slot = key[:, None] - start
    valid = (query >= 0) & (query < count[:, None]) & (slot >= 0) & (slot < 3)
    return position[:, None] + dilation * offset[None, :], slot, valid


@triton.jit
def _key_value_gradient(
    QKV,
    Grad,
    Probability,
    DScore,
    DQKV,
    H: tl.constexpr,
    W: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    size = H * W
    bh = tl.program_id(1)
    key = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    candidate = tl.arange(0, 32)
    channel = tl.arange(0, 16)
    row = key // W
    col = key % W
    query_row, row_slot, row_valid = _reverse_axis(row, candidate // 5 - 2, H, D)
    query_col, col_slot, col_valid = _reverse_axis(col, candidate % 5 - 2, W, D)
    valid = (key[:, None] < size) & (candidate[None, :] < 25) & row_valid & col_valid
    query = query_row * W + query_col
    p_offset = (bh * size + query) * 9 + row_slot * 3 + col_slot
    q_offset = _value_offset(
        bh, query[:, :, None], channel[None, None, :], size, HEADS, 3
    )
    o_offset = _value_offset(
        bh, query[:, :, None], channel[None, None, :], size, HEADS, 1
    )
    prob = tl.load(Probability + p_offset, valid, other=0)
    ds = tl.load(DScore + p_offset, valid, other=0)
    q = tl.load(QKV + q_offset, valid[:, :, None], other=0) * 0.25
    grad = tl.load(Grad + o_offset, valid[:, :, None], other=0)
    kv_offset = _value_offset(bh, key[:, None], channel[None, :], size, HEADS, 3)
    tl.store(
        DQKV + kv_offset + HEADS * 16,
        tl.sum(ds[:, :, None] * q, 1),
        key[:, None] < size,
    )
    tl.store(
        DQKV + kv_offset + HEADS * 32,
        tl.sum(prob[:, :, None] * grad, 1),
        key[:, None] < size,
    )


_BLOCK = 16
_BIAS_BLOCK = 1024


class _Neighborhood(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, rpb, dilation, save):
        batch, height, width, _, heads, channels = qkv.shape
        output = qkv.new_empty((batch, height, width, heads, channels))
        probability = (
            qkv.new_empty((batch, heads, height * width, 9)) if save else output
        )
        tiles = triton.cdiv(height * width, _BLOCK)
        with torch.cuda.device(qkv.device):
            _forward[(tiles, batch * heads)](
                qkv,
                rpb,
                output,
                probability,
                height,
                width,
                heads,
                dilation,
                _BLOCK,
                save,
                num_warps=4,
            )
        if save:
            ctx.save_for_backward(qkv, output, probability)
            ctx.dilation = dilation
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        qkv, output, probability = ctx.saved_tensors
        batch, height, width, _, heads, _ = qkv.shape
        tiles = triton.cdiv(height * width, _BLOCK)
        grid = (tiles, batch * heads)
        grad = grad.contiguous()
        dqkv = torch.empty_like(qkv)
        ds = torch.empty_like(probability)
        bias_tiles = triton.cdiv(height * width, _BIAS_BLOCK)
        bias_part = qkv.new_empty((batch, heads, 25, bias_tiles))
        with torch.cuda.device(qkv.device):
            _query_gradient[grid](
                qkv,
                output,
                probability,
                grad,
                dqkv,
                ds,
                height,
                width,
                heads,
                ctx.dilation,
                _BLOCK,
                num_warps=4,
            )
            _key_value_gradient[grid](
                qkv,
                grad,
                probability,
                ds,
                dqkv,
                height,
                width,
                heads,
                ctx.dilation,
                _BLOCK,
                num_warps=4,
            )
            _bias_gradient[(bias_tiles, batch * heads, 25)](
                ds,
                bias_part,
                height,
                width,
                ctx.dilation,
                _BIAS_BLOCK,
                bias_tiles,
                num_warps=4,
            )
        return dqkv, bias_part.sum(dim=(0, 3)).reshape(heads, 5, 5), None, None


def fused_neighborhood_attention(q, k, v, rpb, dilation):
    qkv = torch.stack([tensor.permute(0, 2, 3, 1, 4) for tensor in (q, k, v)], dim=3)
    output = packed_neighborhood_attention(qkv, rpb, dilation)
    return output.permute(0, 3, 1, 2, 4)


def packed_neighborhood_attention(qkv, rpb, dilation):
    if qkv.dtype != torch.float32 or rpb.dtype != torch.float32:
        raise ValueError("Fused CUDA attention requires FP32 and 16 channels per head")
    save = torch.is_grad_enabled() and (qkv.requires_grad or rpb.requires_grad)
    return _Neighborhood.apply(qkv.contiguous(), rpb.contiguous(), dilation, save)

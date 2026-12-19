"""FP32 F(2×2, 3×3) convolution for stride one and one-pixel zero padding."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _columns(values, BLOCK: tl.constexpr, OP: tl.constexpr):
    a = tl.gather(values, tl.full((BLOCK, 4, 1), 0, tl.int32), 2).reshape(BLOCK, 4)
    b = tl.gather(values, tl.full((BLOCK, 4, 1), 1, tl.int32), 2).reshape(BLOCK, 4)
    c = tl.gather(values, tl.full((BLOCK, 4, 1), 2, tl.int32), 2).reshape(BLOCK, 4)
    d = tl.gather(values, tl.full((BLOCK, 4, 1), 3, tl.int32), 2).reshape(BLOCK, 4)
    zero = tl.full((BLOCK, 4), 0.0, tl.float32)
    if OP == "input":  # Bᵀ x B
        r0, r1, r2, r3 = a - c, b + c, c - b, b - d
    elif OP == "filter":  # G w Gᵀ
        r0, r1, r2, r3 = a, 0.5 * (a + b + c), 0.5 * (a - b + c), c
    elif OP == "output":  # Aᵀ m A
        r0, r1, r2, r3 = a + b + c, b - c - d, zero, zero
    elif OP == "output_grad":  # A dy Aᵀ
        r0, r1, r2, r3 = a, a + b, a - b, -b
    else:  # Gᵀ du G
        r0, r1, r2, r3 = a + 0.5 * (b + c), 0.5 * (b - c), d + 0.5 * (b + c), zero
    return tl.join(tl.join(r0, r2), tl.join(r1, r3)).reshape(BLOCK, 4, 4)


@triton.jit
def _transform(values, BLOCK: tl.constexpr, OP: tl.constexpr):
    rows = _columns(values, BLOCK, OP)
    return tl.permute(_columns(tl.permute(rows, (0, 2, 1)), BLOCK, OP), (0, 2, 1))


@triton.jit
def _feature_transform(
    Source,
    Target,
    Bias,
    B: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    TH: tl.constexpr,
    TW: tl.constexpr,
    BLOCK: tl.constexpr,
    OP: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    count = B * TH * TW * C
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    channel = index % C
    tile = index // C
    axis = tl.arange(0, 4)
    row = axis[None, :, None]
    col = axis[None, None, :]
    batch = tile[:, None, None] // (TH * TW)
    y = 2 * (tile[:, None, None] // TW % TH) + row
    x = 2 * (tile[:, None, None] % TW) + col
    transformed_offset = (row * 4 + col) * count + index[:, None, None]
    valid = index[:, None, None] < count
    if OP == "output":
        values = tl.load(Source + transformed_offset, valid, other=0)
        result = _transform(values, BLOCK, OP)
        if HAS_BIAS:
            bias = tl.load(Bias + channel)
            result = result + bias[:, None, None]
        offset = ((batch * H + y) * W + x) * C + channel[:, None, None]
        tl.store(
            Target + offset, result, valid & (row < 2) & (col < 2) & (y < H) & (x < W)
        )
    else:
        if OP == "input":
            y, x = y - 1, x - 1
            layout_mask = (y >= 0) & (x >= 0)
        else:
            layout_mask = (row < 2) & (col < 2)
        offset = ((batch * H + y) * W + x) * C + channel[:, None, None]
        values = tl.load(
            Source + offset, valid & layout_mask & (y < H) & (x < W), other=0
        )
        tl.store(Target + transformed_offset, _transform(values, BLOCK, OP), valid)


@triton.jit
def _filter_transform(
    Source, Target, COUNT: tl.constexpr, BLOCK: tl.constexpr, OP: tl.constexpr
):
    pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    axis = tl.arange(0, 4)
    row, col = axis[None, :, None], axis[None, None, :]
    spatial = pair[:, None, None] * 9 + row * 3 + col
    transformed = (row * 4 + col) * COUNT + pair[:, None, None]
    valid = pair[:, None, None] < COUNT
    if OP == "filter":
        values = tl.load(Source + spatial, valid & (row < 3) & (col < 3), other=0)
        tl.store(Target + transformed, _transform(values, BLOCK, OP), valid)
    else:
        values = tl.load(Source + transformed, valid, other=0)
        tl.store(
            Target + spatial,
            _transform(values, BLOCK, OP),
            valid & (row < 3) & (col < 3),
        )


_FEATURE_BLOCK = 32
_FILTER_BLOCK = 32
_WEIGHT_PARTS = 8


def _features(x, operation):
    b, c, h, w = x.shape
    th, tw = triton.cdiv(h, 2), triton.cdiv(w, 2)
    tiles = b * th * tw
    x = x.contiguous(memory_format=torch.channels_last)
    result = x.new_empty((16, tiles, c))
    _feature_transform[(triton.cdiv(tiles * c, _FEATURE_BLOCK),)](
        x, result, result, b, h, w, c, th, tw, _FEATURE_BLOCK, operation, False
    )
    return result


def _output(m, shape, bias):
    b, c, h, w = shape
    th, tw = triton.cdiv(h, 2), triton.cdiv(w, 2)
    result = torch.empty(
        shape, dtype=m.dtype, device=m.device, memory_format=torch.channels_last
    )
    _feature_transform[(triton.cdiv(b * th * tw * c, _FEATURE_BLOCK),)](
        m,
        result,
        result if bias is None else bias.contiguous(),
        b,
        h,
        w,
        c,
        th,
        tw,
        _FEATURE_BLOCK,
        "output",
        bias is not None,
    )
    return result


def _filters(weight):
    o, i = weight.shape[:2]
    packed = weight.new_empty((16, o, i))
    _filter_transform[(triton.cdiv(o * i, _FILTER_BLOCK),)](
        weight.contiguous(), packed, o * i, _FILTER_BLOCK, "filter"
    )
    return packed


def _apply(features, weight, shape, bias=None):
    result = torch.bmm(features, _filters(weight).transpose(1, 2))
    return _output(result, shape, bias)


def _weight_adjoint(features, grad):
    transformed = _features(grad, "output_grad")
    _, tiles, i = features.shape
    o = transformed.shape[-1]
    if tiles % _WEIGHT_PARTS == 0:
        # Independent partial GEMMs and a fixed-order FP32 reduction.
        dy = transformed.reshape(16 * _WEIGHT_PARTS, -1, o)
        x = features.reshape(16 * _WEIGHT_PARTS, -1, i)
        partials = torch.bmm(dy.transpose(1, 2), x)
        values = partials.reshape(16, _WEIGHT_PARTS, o, i).sum(dim=1).contiguous()
    else:
        values = torch.bmm(transformed.transpose(1, 2), features)
    dw = values.new_empty((o, i, 3, 3))
    _filter_transform[(triton.cdiv(o * i, _FILTER_BLOCK),)](
        values, dw, o * i, _FILTER_BLOCK, "filter_grad"
    )
    return dw


class _WinogradConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias):
        features = _features(x, "input")
        ctx.save_for_backward(features, weight)
        ctx.input_shape = x.shape
        return _apply(
            features, weight, (x.shape[0], weight.shape[0], *x.shape[-2:]), bias
        )

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        features, weight = ctx.saved_tensors
        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            # The data adjoint is a padded cross-correlation with flipped kernels.
            rotated = weight.transpose(0, 1).flip((2, 3))
            dx = _apply(_features(grad, "input"), rotated, ctx.input_shape)
        if ctx.needs_input_grad[1]:
            dw = _weight_adjoint(features, grad)
        if ctx.needs_input_grad[2]:
            db = grad.sum(dim=(0, 2, 3))
        return dx, dw, db


def winograd_convolution(x, weight, bias):
    return _WinogradConvolution.apply(x, weight, bias)

"""FP32 channel LayerNorm with optional mean over spatial positions."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _forward(
    X,
    W,
    B,
    Y,
    M,
    R,
    Part,
    Rows: tl.constexpr,
    C: tl.constexpr,
    T: tl.constexpr,
    EPS: tl.constexpr,
    GAP: tl.constexpr,
):
    tile, batch = tl.program_id(0), tl.program_id(1)
    p = tile * T + tl.arange(0, T)
    ch = tl.arange(0, C)
    idx = (batch * Rows + p[:, None]) * C + ch[None, :]
    x = tl.load(X + idx, p[:, None] < Rows, 0)
    mean = tl.sum(x, 1) / C
    xc = x - mean[:, None]
    r = tl.rsqrt(tl.sum(xc * xc, 1) / C + EPS)
    weight = tl.load(W + ch)
    bias = tl.load(B + ch)
    y = xc * r[:, None] * weight[None, :] + bias[None, :]
    tl.store(Y + idx, y, p[:, None] < Rows)
    tl.store(M + batch * Rows + p, mean, p < Rows)
    tl.store(R + batch * Rows + p, r, p < Rows)
    if GAP:
        total = tl.sum(tl.where(p[:, None] < Rows, y, 0.0), 0)
        tl.store(Part + (batch * tl.cdiv(Rows, T) + tile) * C + ch, total)


@triton.jit
def _backward(
    X,
    W,
    G,
    GGap,
    M,
    R,
    DX,
    DW,
    DB,
    Rows: tl.constexpr,
    C: tl.constexpr,
    T: tl.constexpr,
    GAP: tl.constexpr,
):
    tile, batch = tl.program_id(0), tl.program_id(1)
    p = tile * T + tl.arange(0, T)
    ch = tl.arange(0, C)
    idx = (batch * Rows + p[:, None]) * C + ch[None, :]
    x = tl.load(X + idx, p[:, None] < Rows, 0)
    mean = tl.load(M + batch * Rows + p, p < Rows, 0)
    r = tl.load(R + batch * Rows + p, p < Rows, 0)
    xhat = (x - mean[:, None]) * r[:, None]
    gy = tl.load(G + idx, p[:, None] < Rows, 0)
    if GAP:
        gy = gy + tl.load(GGap + batch * C + ch)[None, :] / Rows
    g = gy * tl.load(W + ch)[None, :]
    dx = (g - tl.sum(g, 1)[:, None] / C - xhat * tl.sum(g * xhat, 1)[:, None] / C) * r[
        :, None
    ]
    tl.store(DX + idx, dx, p[:, None] < Rows)
    part = (batch * tl.cdiv(Rows, T) + tile) * C + ch
    tl.store(DW + part, tl.sum(tl.where(p[:, None] < Rows, gy * xhat, 0.0), 0))
    tl.store(DB + part, tl.sum(tl.where(p[:, None] < Rows, gy, 0.0), 0))


class _Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps, spatial_mean):
        batch, h, width, c = x.shape
        rows = h * width
        tile_rows = 32 if c <= 64 else 16
        tiles = triton.cdiv(rows, tile_rows)
        output = torch.empty_like(x)
        means = x.new_empty((batch, rows))
        inverse_std = torch.empty_like(means)
        partials = x.new_empty((batch, tiles, c)) if spatial_mean else x
        _forward[(tiles, batch)](
            x,
            weight,
            bias,
            output,
            means,
            inverse_std,
            partials,
            rows,
            c,
            tile_rows,
            eps,
            spatial_mean,
            num_warps=4,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(x, weight, means, inverse_std)
        ctx.spatial_mean = spatial_mean
        return (output, partials.sum(dim=1) / rows) if spatial_mean else output

    @staticmethod
    @once_differentiable
    def backward(ctx, *outputs):
        x, weight, means, inverse_std = ctx.saved_tensors
        batch, h, width, c = x.shape
        rows = h * width
        tile_rows = 32 if c <= 64 else 16
        tiles = triton.cdiv(rows, tile_rows)
        output_grad = outputs[0].contiguous()
        mean_grad = outputs[1].contiguous() if ctx.spatial_mean else output_grad
        dx = torch.empty_like(x)
        dw = x.new_empty((batch, tiles, c))
        db = torch.empty_like(dw)
        _backward[(tiles, batch)](
            x,
            weight,
            output_grad,
            mean_grad,
            means,
            inverse_std,
            dx,
            dw,
            db,
            rows,
            c,
            tile_rows,
            ctx.spatial_mean,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return dx, dw.sum(dim=(0, 1)), db.sum(dim=(0, 1)), None, None


def channel_norm(x, weight, bias, eps, *, spatial_mean=False):
    return _Norm.apply(x.contiguous(), weight, bias, eps, spatial_mean)

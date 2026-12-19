"""Dispatch optional ResBlock convolution without changing parameters or keys."""

import torch
from torch.nn import functional as F
from torch.autograd.function import once_differentiable

from deblur.models.convolution_policy import BATCHES, SIZES, shape_key


class _PinnedConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, plans, limit):
        from deblur.models.convolution_cudnn import execute

        ctx.save_for_backward(x, weight)
        ctx.plans = plans
        ctx.limit = limit
        spec = plans["forward"]
        if spec is None:
            return F.conv2d(x, weight, bias, padding=1)
        y = execute("forward", x.shape, x, weight, None, spec, limit)
        if bias is not None:
            y.add_(bias.view(1, -1, 1, 1))
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        from deblur.models.convolution_cudnn import execute

        x, weight = ctx.saved_tensors
        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            spec = ctx.plans["data_grad"]
            if spec is None:
                dx = torch.nn.grad.conv2d_input(x.shape, weight, grad, padding=1)
            else:
                dx = execute("data_grad", x.shape, None, weight, grad, spec, ctx.limit)
        if ctx.needs_input_grad[1]:
            spec = ctx.plans["filter_grad"]
            if spec is None:
                dw = torch.nn.grad.conv2d_weight(x, weight.shape, grad, padding=1)
            else:
                dw = execute("filter_grad", x.shape, x, None, grad, spec, ctx.limit)
        if ctx.needs_input_grad[2]:
            db = grad.sum(dim=(0, 2, 3))
        return dx, dw, db, None, None


def resblock_convolution(x, layer, policy):
    backend = policy["backend"]
    n, c, h, w = x.shape
    if (
        backend == "torch"
        or c not in policy["channels"]
        or n not in BATCHES
        or h != w
        or h != SIZES[c]
        or x.dtype != torch.float32
        or layer.weight.dtype != torch.float32
        or not x.is_cuda
        or not torch.is_grad_enabled()
    ):
        return layer(x)
    if backend == "winograd":
        from deblur.models.convolution_winograd import winograd_convolution

        return winograd_convolution(x, layer.weight, layer.bias)
    plans = policy["plans"][shape_key(x.shape)]
    if all(spec is None for spec in plans.values()):
        return layer(x)
    return _PinnedConvolution.apply(
        x, layer.weight, layer.bias, plans, policy["workspace_bytes"]
    )

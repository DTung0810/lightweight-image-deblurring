from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from deblur.io import write_json
from deblur.models.attention import (
    NeighborhoodAttention,
    axis_indices,
    neighborhood_attention,
)
from deblur.models.attention_reference import reference_attention


def _inputs(shape, heads, dtype, batch=1):
    generator = torch.Generator().manual_seed(100)
    qkv = [
        torch.randn(batch, heads, *shape, 16, generator=generator, dtype=dtype) * 0.25
        for _ in range(3)
    ]
    return qkv + [torch.randn(heads, 5, 5, generator=generator, dtype=dtype) * 0.02]


def _outputs(implementation, inputs, dilation, device):
    values = [tensor.to(device).requires_grad_() for tensor in inputs]
    scores = implementation(*values, dilation)
    grads = torch.autograd.grad(scores.square().mean(), values)
    return [scores.detach().cpu(), *(grad.detach().cpu() for grad in grads)]


def test_boundary_examples():
    keys, bias = axis_indices(10, 3)
    assert keys[[0, 4, 8, 9]].tolist() == [[0, 3, 6], [1, 4, 7], [2, 5, 8], [3, 6, 9]]
    assert bias[[0, 4, 8, 9]].tolist() == [[2, 3, 4], [1, 2, 3], [0, 1, 2], [0, 1, 2]]


def _projection_oracle(module, image):
    b, h, w, c = image.shape
    lower = 3 * module.dilation
    padded = F.pad(image, (0, 0, 0, max(0, lower - w), 0, max(0, lower - h)))
    ph, pw = padded.shape[1:3]
    projected = F.linear(padded, module.qkv.weight, module.qkv.bias)
    q, k, v = [
        tensor.reshape(b, ph, pw, module.heads, 16).permute(0, 3, 1, 2, 4)
        for tensor in projected.split(c, dim=-1)
    ]
    result = reference_attention(q, k, v, module.rpb, module.dilation)
    result = result.permute(0, 2, 3, 1, 4).reshape(b, ph, pw, c)[:, :h, :w]
    return F.linear(result, module.projection.weight, module.projection.bias)


def _projection_comparison(device, tolerance):
    module = NeighborhoodAttention(32, 2, 3).to(dtype=torch.float64)
    seed = torch.Generator().manual_seed(100)
    image = torch.randn(1, 4, 7, 32, generator=seed, dtype=torch.float64) * 0.25
    reference_image = image.clone().requires_grad_()
    reference = _projection_oracle(module, reference_image)
    reference_gradients = torch.autograd.grad(
        reference.square().mean(), (reference_image, *module.parameters())
    )
    if torch.device(device).type == "cuda":
        module = module.to(device, dtype=torch.float32)
        image = image.float()
    production_image = image.to(device).requires_grad_()
    tested = module(production_image)
    tested_gradients = torch.autograd.grad(
        tested.square().mean(), (production_image, *module.parameters())
    )
    for actual, expected in zip(
        (tested, *tested_gradients), (reference, *reference_gradients)
    ):
        torch.testing.assert_close(
            actual.detach().cpu().double(),
            expected.detach(),
            atol=tolerance[0],
            rtol=tolerance[1],
        )


def test_reference_and_projection_cpu(request):
    rows = []
    for dilation, shape in ((1, (4, 5)), (3, (10, 11))):
        values = _inputs(shape, 2, torch.float64)
        expected = _outputs(reference_attention, values, dilation, "cpu")
        actual = _outputs(neighborhood_attention, values, dilation, "cpu")
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-11)
        rows.append(
            {
                "shape": shape,
                "dilation": dilation,
                "max_differences": [
                    (a - b).abs().max().item() for a, b in zip(actual, expected)
                ],
            }
        )
    _projection_comparison("cpu", (1e-12, 1e-11))
    if request.config.getoption("--gate-evidence"):
        write_json(
            Path("audit/platform_natten_boundary_result.json"),
            {
                "semantics": "NATTEN 0.14.6 as locked in A.4",
                "compared_to": "independent Python lattice oracle",
                "cases": rows,
                "boundary_example": {
                    "shape": [10],
                    "dilation": 3,
                    "queries": [0, 4, 8, 9],
                },
            },
        )


def _adam_step_comparison(device):
    torch.manual_seed(100)
    reference = NeighborhoodAttention(32, 2, 3).to(device)
    fused = deepcopy(reference)
    image = torch.randn(4, 4, 7, 32, device=device) * 0.25
    optimizers = (
        torch.optim.Adam(reference.parameters(), lr=1e-4, foreach=False, fused=False),
        torch.optim.Adam(fused.parameters(), lr=1e-4, foreach=False, fused=True),
    )
    expected = _projection_oracle(reference, image)
    actual = fused(image)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    expected.square().mean().backward()
    actual.square().mean().backward()
    for first, second in zip(reference.parameters(), fused.parameters()):
        torch.testing.assert_close(second.grad, first.grad, atol=1e-4, rtol=1e-3)
    for optimizer in optimizers:
        optimizer.step()
    for first, second in zip(reference.parameters(), fused.parameters()):
        torch.testing.assert_close(second, first, atol=5e-6, rtol=1e-4)
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(
                optimizers[1].state[second][key],
                optimizers[0].state[first][key],
                atol=1e-6,
                rtol=1e-3,
            )
        assert (
            optimizers[0].state[first]["step"].item()
            == optimizers[1].state[second]["step"].item()
            == 1
        )


@pytest.mark.gpu
def test_gpu_operator(target, evidence):
    _, device, _ = target
    rows = []
    cases = [
        (dilation, heads, (3 * dilation, 3 * dilation + 1), 1)
        for dilation, heads in ((1, 2), (9, 8), (18, 4), (36, 2))
    ]
    cases.append((3, 4, (22, 25), 2))
    for dilation, heads, shape, batch in cases:
        values = _inputs(shape, heads, torch.float32, batch)
        expected = _outputs(
            reference_attention, [x.double() for x in values], dilation, "cpu"
        )
        actual = _outputs(neighborhood_attention, values, dilation, device)
        repeated = _outputs(neighborhood_attention, values, dilation, device)
        comparisons = []
        for index, (first, oracle, second) in enumerate(
            zip(actual, expected, repeated)
        ):
            atol, rtol = (1e-5, 1e-4) if not index else (1e-4, 1e-3)
            torch.testing.assert_close(first.double(), oracle, atol=atol, rtol=rtol)
            assert torch.equal(first, second)
            difference = (first.double() - oracle).abs()
            comparisons.append(
                {
                    "max_absolute": difference.max().item(),
                    "max_relative": (difference / oracle.abs().clamp_min(atol))
                    .max()
                    .item(),
                    "norm": first.norm().item(),
                }
            )
        rows.append(
            {
                "dilation": dilation,
                "heads": heads,
                "batch": batch,
                "shape": shape,
                "comparisons": comparisons,
            }
        )
    _projection_comparison(device, (1e-5, 1e-4))
    _adam_step_comparison(device)
    evidence(
        target,
        "G1",
        {
            "forward",
            "gradients",
            "deterministic_repeat",
            "boundaries",
            "small_map",
            "adam_step",
        },
        details={
            "cases": rows,
            "forward_tolerance": [1e-5, 1e-4],
            "gradient_tolerance": [1e-4, 1e-3],
        },
    )

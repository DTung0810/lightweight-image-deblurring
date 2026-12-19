import pytest
import torch
from torch.nn import functional as F

from deblur.config import ConfigError, resolve_machine, resolve_recipe
from deblur.io import write_json
from deblur.models.convolution_policy import (
    DIRECTIONS,
    PLAN_SCHEMA,
    convolution_identity,
    shape_key,
    shapes_for,
)
from deblur.models.network import build_model


def test_convolution_policy_and_model_identity(tmp_path):
    path = tmp_path / "machine.yaml"
    path.write_text(
        "machine_id: local\npaths: {}\nconvolution: {backend: winograd, channels: [128, 64]}\n"
    )
    machine = resolve_machine(path)
    policy = convolution_identity(machine, "fixture", "91002")
    recipe = resolve_recipe("baseline", "formal")
    reference = build_model(recipe).state_dict()
    tuned = build_model(recipe, convolution=policy).state_dict()
    assert reference.keys() == tuned.keys()
    assert all(torch.equal(value, tuned[name]) for name, value in reference.items())
    path.write_text("machine_id: local\npaths: {}\nconvolution: {backend: cuda}\n")
    with pytest.raises(ConfigError, match="convolution.backend"):
        resolve_machine(path)


def test_pinned_plan_requires_all_workloads_and_matches_fingerprint(tmp_path):
    path = tmp_path / "plan.json"
    machine = {
        "convolution": {
            "backend": "cudnn",
            "channels": [128],
            "workspace_mib": 4608,
            "plan_file": str(path),
        }
    }
    plans = {
        shape_key(shape): dict.fromkeys(DIRECTIONS) for shape in shapes_for((128,))
    }
    artifact = {
        "schema": PLAN_SCHEMA,
        "gpu_uuid": "fixture",
        "cudnn_version": "91002",
        "plans": plans,
    }
    write_json(path, artifact)
    first = convolution_identity(machine, "fixture", "91002")
    plans["3x128x64x64"]["filter_grad"] = {"engine": 17, "knobs": []}
    write_json(path, artifact)
    assert (
        first["plans_sha256"]
        != convolution_identity(machine, "fixture", 91002)["plans_sha256"]
    )
    with pytest.raises(ValueError, match="match the CUDA device"):
        convolution_identity(machine, "another", 91002)
    del plans["6x128x64x64"]
    write_json(path, artifact)
    with pytest.raises(ValueError, match="6x128x64x64"):
        convolution_identity(machine, "fixture", 91002)


def _compare_convolution(candidate, device, shape):
    generator = torch.Generator(device=device).manual_seed(100)
    c = shape[1]
    x = (
        torch.randn(shape, device=device, generator=generator)
        .contiguous(memory_format=torch.channels_last)
        .mul_(0.25)
        .requires_grad_()
    )
    weight = (
        torch.randn((c, c, 3, 3), device=device, generator=generator)
        .contiguous(memory_format=torch.channels_last)
        .mul_(0.025)
        .requires_grad_()
    )
    bias = torch.zeros(c, device=device, requires_grad=True)
    dy = torch.randn(shape, device=device, generator=generator).mul_(0.005)

    def run(forward):
        output = forward(x, weight, bias)
        return output, *torch.autograd.grad(output, (x, weight, bias), dy)

    expected = run(lambda x, w, b: F.conv2d(x, w, b, padding=1))
    actual = run(candidate)
    repeated = run(candidate)
    for got, want, repeat in zip(actual, expected, repeated):
        torch.testing.assert_close(got, want, atol=2e-4, rtol=1e-3)
        assert torch.equal(got, repeat)


@pytest.mark.gpu
@pytest.mark.parametrize("shape", ((2, 8, 11, 7), (8, 128, 64, 64), (6, 128, 64, 64)))
def test_winograd_gradients(target, shape):
    from deblur.models.convolution_winograd import winograd_convolution

    _, device, _ = target
    _compare_convolution(winograd_convolution, device, shape)


@pytest.mark.gpu
def test_cudnn_plan_gradients(target):
    from deblur.models.convolution import _PinnedConvolution
    from deblur.models.convolution_cudnn import candidates, workspace_size

    _, device, _ = target
    shape = (3, 128, 64, 64)
    limit = 4608 * 2**20
    plans = {
        d: next(
            spec
            for spec in candidates(device, shape, d)
            if workspace_size(device, shape, d, spec) <= limit
        )
        for d in DIRECTIONS
    }
    _compare_convolution(
        lambda x, w, b: _PinnedConvolution.apply(x, w, b, plans, limit),
        device,
        shape,
    )


@pytest.mark.gpu
def test_fused_layer_norm_and_spatial_mean(target):
    from deblur.models.channel_norm_triton import channel_norm

    _, device, _ = target
    rng = torch.Generator(device=device).manual_seed(100)
    shape = (2, 17, 13, 64)
    x = torch.randn(shape, device=device, generator=rng).requires_grad_()
    weight = torch.randn(64, device=device, generator=rng).requires_grad_()
    bias = torch.randn(64, device=device, generator=rng).requires_grad_()
    dy = torch.randn(shape, device=device, generator=rng) * 0.25
    dg = torch.randn((2, 64), device=device, generator=rng) * 0.25
    expected = F.layer_norm(x, (64,), weight, bias, 1e-5)
    actual, mean = channel_norm(x, weight, bias, 1e-5, spatial_mean=True)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(mean, expected.mean((1, 2)), atol=1e-5, rtol=1e-4)
    first = torch.autograd.grad((actual, mean), (x, weight, bias), (dy, dg))
    second = torch.autograd.grad(
        (expected, expected.mean((1, 2))), (x, weight, bias), (dy, dg)
    )
    for got, want in zip(first, second):
        torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-3)


@pytest.mark.gpu
def test_dmfn_nhwc_pointwise(target):
    from deblur.models.dinat import DMFN

    _, device, _ = target
    module = DMFN(32).to(device, memory_format=torch.channels_last)
    rng = torch.Generator(device=device).manual_seed(100)
    x = (
        torch.rand((3, 32, 19, 17), device=device, generator=rng)
        .contiguous(memory_format=torch.channels_last)
        .requires_grad_()
    )
    parameters = (x, *module.parameters())
    expected = module(x)
    baseline = torch.autograd.grad(expected.square().mean(), parameters)
    module.linear_pointwise = True
    result = module(x)
    candidate = torch.autograd.grad(result.square().mean(), parameters)
    torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-4)
    for got, want in zip(candidate, baseline):
        torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-3)

from copy import deepcopy

import pytest
import torch
from torch import nn

from deblur.config import resolve_recipe
from deblur.models.network import build_model
from deblur.models.stage import RestorationStage, rotate


def test_rotation_rectangular():
    x = torch.arange(2 * 3 * 5 * 9).reshape(2, 3, 5, 9)
    assert torch.equal(rotate(x, 1), x.transpose(2, 3).flip(2))
    assert torch.equal(rotate(rotate(x, 1), -1), x)
    assert rotate(x, 0) is x


class EncoderSpy(nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, x):
        self.inputs.append(x)
        return x, x, 2 * x


class DecoderSpy(nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, deepest, first, second):
        self.inputs.append((deepest, first, second))
        return deepest + first


def test_stage_routing():
    x = torch.arange(3 * 4 * 8, dtype=torch.float32).reshape(1, 3, 4, 8)
    baseline = RestorationStage(resolve_recipe("baseline", "formal")["model"])
    baseline.encoder, baseline.decoder = EncoderSpy(), DecoderSpy()
    assert torch.equal(baseline(x), x * 11)
    first, second = baseline.decoder.inputs
    assert torch.equal(first[1], x)
    assert torch.equal(second[1], rotate(x, 1))
    assert torch.equal(first[0], x * 4)
    assert len(baseline.encoder.inputs) == 2

    control = RestorationStage(resolve_recipe("rotation0", "formal")["model"])
    control.encoder, control.decoder = EncoderSpy(), DecoderSpy()
    assert torch.equal(control(x), x * 11)
    assert len(control.encoder.inputs) == len(control.decoder.inputs) == 1
    assert torch.equal(control.decoder.inputs[0][0], x * 4)


def test_grouped_view_routing():
    x = torch.arange(2 * 3 * 8 * 8, dtype=torch.float32).reshape(2, 3, 8, 8)
    stage = RestorationStage(resolve_recipe("baseline", "formal")["model"])
    stage.encoder, stage.decoder = EncoderSpy(), DecoderSpy()
    native, companion = stage._grouped_views(x, 1)
    assert torch.equal(native, x * 5)
    assert torch.equal(companion, rotate(x, 1) * 5)
    assert len(stage.encoder.inputs) == len(stage.decoder.inputs) == 1
    first, second, third = stage.decoder.inputs[0]
    torch.testing.assert_close(first, torch.cat((x, rotate(x, 1))) * 4)
    torch.testing.assert_close(second, torch.cat((x, rotate(x, 1))))
    assert second is third


def _separate_views(stage, x):
    k = stage.quarter_turns
    n1, n2, n3 = stage.encoder(x)
    r1, r2, r3 = stage.encoder(rotate(x, k))
    fused = n3 + rotate(r3, -k)
    native = stage.decoder(fused, n1, n2)
    companion = stage.decoder(rotate(fused, k), r1, r2)
    return (x + native) + rotate(companion, -k)


@pytest.mark.gpu
def test_grouped_views_match_separate_forward_and_gradients(target):
    _, device, _ = target
    recipe = resolve_recipe("one_stage", "formal")
    stage = build_model(recipe).stages[0].to(device, memory_format=torch.channels_last)
    separate = deepcopy(stage)
    generator = torch.Generator().manual_seed(100)
    image = torch.rand(3, 3, 32, 32, generator=generator) * 0.25
    actual_input = image.to(device, memory_format=torch.channels_last).requires_grad_()
    expected_input = actual_input.detach().clone().requires_grad_()
    actual = stage(actual_input)
    expected = _separate_views(separate, expected_input)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    actual.square().mean().backward()
    expected.square().mean().backward()
    for first, second in zip(
        (actual_input, *stage.parameters()), (expected_input, *separate.parameters())
    ):
        torch.testing.assert_close(first.grad, second.grad, atol=1e-4, rtol=1e-3)


def test_stage_parameters_are_independent_and_initialization_is_stable():
    recipe = resolve_recipe("baseline", "formal")
    a, b = build_model(recipe), build_model(recipe)
    assert len(a.stages) == 2
    first, second = (dict(stage.named_parameters()) for stage in a.stages)
    assert not ({id(p) for p in first.values()} & {id(p) for p in second.values()})
    assert not torch.equal(
        first["encoder.stem.0.weight"], second["encoder.stem.0.weight"]
    )
    assert torch.equal(
        a.stages[0].encoder.stem[0].weight, b.stages[0].encoder.stem[0].weight
    )

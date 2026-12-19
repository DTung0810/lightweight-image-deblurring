import pytest
import torch

from deblur.config import EXPERIMENTS, resolve_recipe
from deblur.losses.restoration import restoration_loss
from deblur.models.dinat import DiNATBlock
from deblur.models.network import build_model
from deblur.models.resblock import ResBlock


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_parameter_count_and_shape(experiment):
    model = build_model(resolve_recipe(experiment, "formal"))
    assert (
        sum(p.numel() for p in model.parameters())
        == {
            "baseline": 7_507_442,
            "rotation0": 7_507_442,
            "one_stage": 3_753_721,
            "no_dinat": 10_943_174,
        }[experiment]
    )
    if experiment == "no_dinat":
        assert not any(isinstance(block, DiNATBlock) for block in model.modules())
        for stage in model.stages:
            for stack, depth in zip(
                (stage.decoder.level3, stage.decoder.level2, stage.decoder.level1),
                (8, 6, 4),
                strict=True,
            ):
                assert len(stack) == depth
                assert all(isinstance(block, ResBlock) for block in stack)
    assert model.to("meta")(torch.empty(1, 3, 64, 72, device="meta")).shape == (
        1,
        3,
        64,
        72,
    )


def test_loss_only_final_and_fft_complex_modulus():
    source = torch.arange(48, dtype=torch.float32).reshape(1, 3, 4, 4)
    target = source.roll(1, dims=-1)
    pixel, frequency, weighted, total = restoration_loss(source, target, 0.1)
    assert torch.allclose(torch.fft.fft2(source).abs(), torch.fft.fft2(target).abs())
    assert frequency.item() > 0
    torch.testing.assert_close(weighted, frequency * 0.1)
    torch.testing.assert_close(total, pixel + weighted)
    assert restoration_loss(source, target, 0)[1] is None


def test_gradients_reach_both_stages():
    recipe = resolve_recipe("baseline", "smoke")
    model = build_model(recipe)
    x = torch.rand(1, 3, 12, 16)
    prediction = model(x)
    restoration_loss(prediction, x, 0.1)[-1].backward()
    for stage in model.stages:
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in stage.parameters()
        )


@pytest.mark.parametrize("width", (4, 5, 1))
def test_half_spectrum_loss_and_gradient_match_full_dft(width):
    generator = torch.Generator().manual_seed(100)
    pred, target = (
        torch.rand(1, 3, 5, width, dtype=torch.float64, generator=generator)
        for _ in range(2)
    )
    pred.requires_grad_()
    actual = restoration_loss(pred, target, 0.1)[1]
    expected = (torch.fft.fft2(pred) - torch.fft.fft2(target)).abs().mean()
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        torch.autograd.grad(actual, pred)[0],
        torch.autograd.grad(expected, pred)[0],
        rtol=1e-12,
        atol=1e-12,
    )

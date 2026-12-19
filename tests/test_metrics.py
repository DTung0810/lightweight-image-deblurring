import hashlib
import inspect
import shutil
import subprocess
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import io, signal

import deblur.evaluation.metrics as metrics
from deblur.io import write_json


def test_psnr_mse_reduction():
    target = np.zeros((7, 9, 3), dtype=np.float64)
    psnr, mse = metrics.psnr_mse(np.full_like(target, 1 / 8), target)
    assert psnr == pytest.approx(18.06179973983887, abs=1e-12)
    assert mse == pytest.approx(1016.015625, abs=1e-12)
    per_image = np.mean(
        [
            metrics.psnr_mse(np.full_like(target, error), target)[0]
            for error in (1 / 4, 1 / 16)
        ]
    )
    assert per_image == pytest.approx(psnr, abs=1e-12)
    assert metrics.psnr_mse(target, target) == (math.inf, 0)


def _volume_ssim(p, r):
    g = metrics._gaussian(11, 1.5)
    window = np.einsum("i,j,k->ijk", g, g, g)

    def gaussian(x):
        return signal.fftconvolve(np.pad(x, 5, mode="edge"), window, mode="valid")

    a, b = gaussian(p), gaussian(r)
    return np.mean(
        (2 * a * b + 1e-4)
        * (2 * (gaussian(p * r) - a * b) + 9e-4)
        / (
            (a * a + b * b + 1e-4)
            * (gaussian(p * p) + gaussian(r * r) - a * a - b * b + 9e-4)
        )
    )


def test_ssim3d_channels_and_edges():
    a = np.random.default_rng(100).uniform(size=(17, 19, 3))
    b = 1 - a
    a[0, 0, 0], b[0, 0, 2] = 1, 0
    assert metrics.ssim3d(a, b) == pytest.approx(_volume_ssim(a, b), abs=1e-10)
    assert metrics.ssim3d(a, a) == pytest.approx(1, abs=1e-12)


def test_piq_wrapper_on_mixed_parity():
    import piq

    rng = torch.Generator().manual_seed(100)
    a = torch.rand(1, 3, 161, 164, generator=rng)
    b = (a * 0.75 + 0.2).contiguous()
    result = metrics.ms_ssim(a, b)
    kwargs = {
        "kernel_size": 11,
        "kernel_sigma": 1.5,
        "data_range": 1.0,
        "reduction": "none",
        "scale_weights": None,
        "k1": 0.01,
        "k2": 0.03,
    }
    assert result == pytest.approx(
        float(piq.multi_scale_ssim(a, b, **kwargs)), abs=1e-7
    )
    adjusted = piq.multi_scale_ssim(
        a,
        b,
        **(
            kwargs
            | {"scale_weights": torch.tensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])}
        ),
    )
    assert abs(result - adjusted.item()) > 1e-7
    independent = _ms_ssim_fp64(a.numpy()[0], b.numpy()[0])
    assert result == pytest.approx(independent, abs=2e-5)


def _ms_ssim_fp64(prediction, reference):
    prediction, reference = prediction.astype(np.float64), reference.astype(np.float64)
    gaussian = metrics._gaussian(11, 1.5)
    kernel = np.outer(gaussian, gaussian)
    levels = []
    for scale in range(5):
        channel_scores = []
        for a, b in zip(prediction, reference):

            def smooth(x):
                return signal.convolve2d(x, kernel, mode="valid")

            mx, my = smooth(a), smooth(b)
            vx, vy = smooth(a * a) - mx * mx, smooth(b * b) - my * my
            contrast = (2 * (smooth(a * b) - mx * my) + 9e-4) / (vx + vy + 9e-4)
            score = (
                contrast
                if scale < 4
                else contrast * (2 * mx * my + 1e-4) / (mx * mx + my * my + 1e-4)
            )
            channel_scores.append(max(float(score.mean()), 0.0))
        levels.append(channel_scores)
        if scale < 4:
            padding = max(prediction.shape[-2] % 2, prediction.shape[-1] % 2)

            def downsample(array):
                array = np.pad(array, ((0, 0), (padding, 0), (padding, 0)), mode="edge")
                height, width = (size // 2 * 2 for size in array.shape[-2:])
                return (
                    array[:, :height, :width]
                    .reshape(3, height // 2, 2, width // 2, 2)
                    .mean((2, 4))
                )

            prediction, reference = downsample(prediction), downsample(reference)
    weights = np.array([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])
    return np.prod(np.asarray(levels) ** weights[:, None], axis=0).mean()


def test_vif_rounding_order_and_filtering(monkeypatch):
    colors = np.array(
        [
            [
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.5 / 255, 0.0, 0.0],
            ]
        ]
    )
    assert metrics.luminance8(colors).tolist() == [[16, 235, 81, 145, 41, 17]]
    a = np.random.default_rng(100).uniform(60, 160, size=(173, 183))
    b = (a - 100) * 1.25 + 100
    actual = metrics.vif(a, b)
    assert actual > 1
    assert metrics.vif(b, a) != pytest.approx(actual)
    assert metrics.vif(np.zeros_like(a), b) is None

    def direct(image, weights, axes, valid=False):
        assert axes == (0, 1) and valid
        return signal.convolve2d(image, np.outer(weights, weights), mode="valid")

    monkeypatch.setattr(metrics, "_filter", direct)
    assert metrics.vif(a, b) == pytest.approx(actual, abs=1e-9)


def _vif_matlab_crosscheck(reference, tmp_path):
    if reference is None:
        return "NOT_RUN"
    reference = Path(reference).resolve()
    expected_hash = "0fd55a75c742845157e292ad505a27f2415c3bf58452982d1a81c7eadb24eac1"
    assert hashlib.sha256(reference.read_bytes()).hexdigest() == expected_hash
    octave, matlab = shutil.which("octave"), shutil.which("matlab")
    if octave is None and matlab is None:
        return "NOT_RUN"

    def quoted(path):
        return "'" + path.as_posix().replace("'", "''") + "'"

    a = np.random.default_rng(100).uniform(60, 160, size=(173, 183))
    b = (a - 100) * 1.25 + 100
    source, result = tmp_path / "vif_inputs.mat", tmp_path / "vif_result.mat"
    io.savemat(source, {"a": a, "b": b})
    work = (
        f"addpath({quoted(reference.parent)}); load({quoted(source)}); "
        f"value=vifp_mscale(a,b); save({quoted(result)},'value','-mat');"
    )
    if octave:
        command = [octave, "--quiet", "--no-gui", "--eval", "pkg load image; " + work]
    else:
        command = [matlab, "-batch", work]
    subprocess.run(command, check=True)
    expected = io.loadmat(result)["value"].item()
    assert metrics.vif(a, b) == pytest.approx(expected, abs=1e-9)
    return "PASS"


@pytest.mark.gpu
def test_metric_evidence(target, evidence, monkeypatch, request, tmp_path):
    import piq

    test_psnr_mse_reduction()
    test_ssim3d_channels_and_edges()
    test_piq_wrapper_on_mixed_parity()
    with monkeypatch.context() as patch:
        test_vif_rounding_order_and_filtering(patch)
    vif_reference = _vif_matlab_crosscheck(
        request.config.getoption("--vif-reference"), tmp_path
    )
    source = Path(inspect.getfile(piq.multi_scale_ssim))
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    details = {
        "piq_source_sha256": source_hash,
        "piq_version": piq.__version__,
        "seeds": [100],
        "psnr_mse_atol": 1e-12,
        "ssim3d_atol": 1e-10,
        "ms_ssim_atol": 1e-7,
        "vif_atol": 1e-9,
        "vif_matlab_crosscheck": vif_reference,
    }
    if request.config.getoption("--gate-evidence"):
        write_json("audit/metrics_fixture_report.json", details | {"status": "PASS"})
    evidence(
        target,
        "metric_reports",
        {"psnr_mse", "ssim3d", "ms_ssim", "vif"},
        details=details,
    )

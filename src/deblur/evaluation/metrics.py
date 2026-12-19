"""Metric implementations for the DeblurNet evaluation protocol."""

import math

import numpy as np
from scipy.ndimage import correlate1d

NAMES = ("psnr", "ssim", "ms_ssim", "vif", "mse")


def _gaussian(window, sigma):
    x = np.arange(window, dtype=np.float64) - window // 2
    weights = np.exp(-0.5 * (x / sigma) ** 2)
    return weights / weights.sum()


def _filter(image, weights, axes, valid=False):
    radius = len(weights) // 2
    output = image
    for axis in axes:
        if valid and output.shape[axis] < len(weights):
            raise ValueError("Insufficient pixels for a valid Gaussian window")
        output = correlate1d(output, weights, axis=axis, mode="nearest")
        if valid:
            bounds = [slice(None)] * output.ndim
            bounds[axis] = slice(radius, -radius)
            output = output[tuple(bounds)]
    return output


def psnr_mse(prediction, reference):
    error = float(np.mean((prediction - reference) ** 2))
    return (-10 * math.log10(error) if error else math.inf), 255**2 * error


def ssim3d(prediction, reference):
    weights = _gaussian(11, 1.5)

    def smooth(image):
        return _filter(image, weights, (0, 1, 2))

    mx, my = smooth(prediction), smooth(reference)
    vx, vy = smooth(prediction**2) - mx**2, smooth(reference**2) - my**2
    covariance = smooth(prediction * reference) - mx * my
    c1, c2 = 1e-4, 9e-4
    score = (
        (2 * mx * my + c1)
        * (2 * covariance + c2)
        / ((mx**2 + my**2 + c1) * (vx + vy + c2))
    )
    return float(score.mean())


def ms_ssim(prediction, reference):
    import piq
    import torch

    with torch.inference_mode():
        return float(
            piq.multi_scale_ssim(
                prediction,
                reference,
                kernel_size=11,
                kernel_sigma=1.5,
                data_range=1.0,
                reduction="none",
                scale_weights=None,
                k1=0.01,
                k2=0.03,
            ).item()
        )


def luminance8(rgb):
    quantized = np.floor(rgb.astype(np.float64) * 255.0 + 0.5) / 255.0
    r, g, b = np.moveaxis(quantized, -1, 0)
    return np.floor(16.0 + 65.481 * r + 128.553 * g + 24.966 * b + 0.5)


def vif(reference, distorted):
    numerator = denominator = 0.0
    eps = 1e-10
    for scale, window in enumerate((17, 9, 5, 3)):
        weights = _gaussian(window, window / 5)

        def smooth(image):
            return _filter(image, weights, (0, 1), valid=True)

        if scale:
            reference = smooth(reference)[::2, ::2]
            distorted = smooth(distorted)[::2, ::2]
        mx, my = smooth(reference), smooth(distorted)
        vx = np.maximum(smooth(reference**2) - mx**2, 0)
        vy = np.maximum(smooth(distorted**2) - my**2, 0)
        covariance = smooth(reference * distorted) - mx * my
        gain = covariance / (vx + eps)
        residual = vy - gain * covariance
        flat_reference = vx < eps
        residual[flat_reference] = vy[flat_reference]
        gain[flat_reference] = 0
        vx[flat_reference] = 0
        flat_distorted = vy < eps
        gain[flat_distorted] = 0
        residual[flat_distorted] = 0
        negative = gain < 0
        residual[negative] = vy[negative]
        gain[negative] = 0
        residual = np.maximum(residual, eps)
        numerator += np.log10(1 + gain**2 * vx / (residual + 2)).sum()
        denominator += np.log10(1 + vx / 2).sum()
    return float(numerator / denominator) if denominator else None


def score_image(prediction, reference, *, reference_luminance=None):
    """Take clipped CPU FP32 RGB NCHW tensors of batch size one."""
    p, r = (
        tensor[0].permute(1, 2, 0).numpy().astype(np.float64)
        for tensor in (prediction, reference)
    )
    psnr, mse = psnr_mse(p, r)
    scores = {"psnr": psnr, "ssim": ssim3d(p, r), "mse": mse}
    reasons = {}
    if min(p.shape[:2]) >= 161:
        scores["ms_ssim"] = ms_ssim(prediction, reference)
    else:
        scores["ms_ssim"] = None
        reasons["ms_ssim"] = "minimum_dimension_161"
    try:
        reference_y = (
            luminance8(r)
            if reference_luminance is None
            else reference_luminance.astype(np.float64)
        )
        scores["vif"] = vif(reference_y, luminance8(p))
    except ValueError:
        scores["vif"] = None
        reasons["vif"] = "insufficient_valid_filter_window"
    if scores["vif"] is None:
        reasons.setdefault("vif", "undefined_reference_information")
    for key, value in scores.items():
        if (
            value is not None
            and not math.isfinite(value)
            and not (key == "psnr" and value == math.inf)
        ):
            scores[key] = None
            reasons[key] = "nonfinite_metric"
    return scores, reasons


def encode_score(value, reason=None):
    if value == math.inf:
        return {"value": None, "status": "positive_infinity"}
    return {
        "value": value,
        "status": reason or ("valid" if value is not None else "undefined"),
    }


def decode_score(value):
    return math.inf if value["status"] == "positive_infinity" else value["value"]

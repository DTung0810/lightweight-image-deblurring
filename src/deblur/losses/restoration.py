import torch
from torch.nn import functional as F


def restoration_loss(prediction, target, lambda_fft, norm="backward"):
    pixel = F.l1_loss(prediction, target)
    if lambda_fft == 0:
        return pixel, None, pixel.new_zeros(()), pixel
    predicted_fft = torch.fft.rfft2(prediction, dim=(-2, -1), norm=norm)
    target_fft = torch.fft.rfft2(target, dim=(-2, -1), norm=norm)
    error = (predicted_fft - target_fft).abs()
    # The omitted columns have the same summed error by Hermitian symmetry.
    interior_end = (prediction.shape[-1] + 1) // 2
    fft = (error.sum() + error[..., 1:interior_end].sum()) / prediction.numel()
    weighted = lambda_fft * fft
    return pixel, fft, weighted, pixel + weighted

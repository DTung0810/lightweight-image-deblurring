import torch
from torch import nn
from torch.nn import functional as F

from deblur.models.attention import NeighborhoodAttention


class ChannelLayerNorm(nn.Module):
    def __init__(self, channels, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, self.eps)


class DMFN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.input_projection = nn.Conv2d(channels, 2 * channels, 1, bias=False)
        self.depthwise = nn.Conv2d(
            2 * channels, 2 * channels, 3, padding=1, groups=2 * channels, bias=False
        )
        self.output_projection = nn.Conv2d(channels, channels, 1, bias=False)
        self.linear_pointwise = False

    def forward(self, x):
        if (
            self.linear_pointwise
            and self.training
            and x.is_cuda
            and x.dtype == torch.float32
            and torch.is_grad_enabled()
        ):
            return self._pointwise_linear(x)
        first, second = self.depthwise(self.input_projection(x)).chunk(2, dim=1)
        return self.output_projection(first * second)

    def _pointwise_linear(self, x):
        native = x.permute(0, 2, 3, 1)
        expanded = F.linear(
            native, self.input_projection.weight[:, :, 0, 0], self.input_projection.bias
        ).permute(0, 3, 1, 2)
        first, second = self.depthwise(expanded).chunk(2, dim=1)
        mixed = (first * second).permute(0, 2, 3, 1)
        return F.linear(
            mixed,
            self.output_projection.weight[:, :, 0, 0],
            self.output_projection.bias,
        ).permute(0, 3, 1, 2)


class DiNATBlock(nn.Module):
    def __init__(self, channels, heads, dilation, eps=1e-5):
        super().__init__()
        self.attention = NeighborhoodAttention(channels, heads, dilation)
        self.norm1 = ChannelLayerNorm(channels, eps)
        self.gate = nn.Conv1d(1, 1, 3, padding=1, bias=False)
        self.norm2 = ChannelLayerNorm(channels, eps)
        self.dmfn = DMFN(channels)
        self.fused_norm = False

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        fused = (
            self.fused_norm
            and self.training
            and x.is_cuda
            and x.dtype == torch.float32
            and x.shape[-1] in (32, 64, 128)
            and torch.is_grad_enabled()
        )
        if fused:
            from deblur.models.channel_norm_triton import channel_norm

            normalized, average = channel_norm(
                x, self.norm1.weight, self.norm1.bias, self.norm1.eps, spatial_mean=True
            )
        else:
            normalized = self.norm1(x)
            average = normalized.mean(dim=(1, 2))
        gate = self.gate(average.unsqueeze(1)).sigmoid().unsqueeze(1)
        attended = torch.addcmul(x, self.attention(normalized), gate)
        if fused:
            features = channel_norm(
                attended, self.norm2.weight, self.norm2.bias, self.norm2.eps
            )
        else:
            features = self.norm2(attended)
        update = self.dmfn(features.permute(0, 3, 1, 2))
        return attended.permute(0, 3, 1, 2) + update

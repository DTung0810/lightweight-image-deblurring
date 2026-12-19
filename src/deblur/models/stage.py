import torch
from torch import nn

from deblur.models.decoder import Decoder
from deblur.models.encoder import Encoder


def rotate(x, quarter_turns):
    return x if quarter_turns == 0 else torch.rot90(x, quarter_turns, (-2, -1))


class RestorationStage(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = Encoder(config)
        self.decoder = Decoder(config)
        self.quarter_turns = config["rotation_angle"] // 90

    def forward(self, x):
        k = self.quarter_turns
        if k and self.training and x.is_cuda and x.shape[-2] == x.shape[-1]:
            native, companion = self._grouped_views(x, k)
            return (x + native) + rotate(companion, -k)
        n1, n2, n3 = self.encoder(x)
        if k == 0:
            residual = self.decoder(n3 + n3, n1, n2)
            return (x + residual) + residual
        r1, r2, r3 = self.encoder(rotate(x, k))
        n3 = n3 + rotate(r3, -k)
        r3 = rotate(n3, k)
        native = self.decoder(n3, n1, n2)
        companion = self.decoder(r3, r1, r2)
        return (x + native) + rotate(companion, -k)

    def _grouped_views(self, x, k):
        companion = rotate(x, k).contiguous(memory_format=torch.channels_last)
        first, second, bottleneck = self.encoder(torch.cat((x, companion)))
        native, companion = bottleneck.chunk(2)
        aligned = native + rotate(companion, -k)
        other = rotate(aligned, k).contiguous(memory_format=torch.channels_last)
        return self.decoder(torch.cat((aligned, other)), first, second).chunk(2)

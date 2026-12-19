import torch.nn as nn

from deblur.models.convolution import resblock_convolution


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.activation = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.convolution = None

    def forward(self, x):
        if self.training and self.convolution is not None:
            hidden = self.activation(
                resblock_convolution(x, self.conv1, self.convolution)
            )
            return x + resblock_convolution(hidden, self.conv2, self.convolution)
        return x + self.conv2(self.activation(self.conv1(x)))

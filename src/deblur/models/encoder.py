from torch import nn

from deblur.models.resblock import ResBlock


class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()

        def stack(level):
            spec = config["encoder"][level]
            return nn.Sequential(
                *(ResBlock(spec["channels"]) for _ in range(spec["resblocks"]))
            )

        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU())
        self.level1 = stack("shallow")
        self.down1 = nn.Sequential(nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU())
        self.level2 = stack("middle")
        self.down2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU()
        )
        self.level3 = stack("deep")

    def forward(self, x):
        first = self.level1(self.stem(x))
        second = self.level2(self.down1(first))
        deepest = self.level3(self.down2(second))
        return first, second, deepest

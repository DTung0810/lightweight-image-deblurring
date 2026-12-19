import torch
from torch import nn

from deblur.models.dinat import DiNATBlock
from deblur.models.resblock import ResBlock


class Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        block = config.get("decoder_block", "dinat")

        def stack(level):
            spec = config["decoder"][level]
            if block == "resblock":
                return nn.Sequential(
                    *(ResBlock(spec["channels"]) for _ in range(spec["dinat_blocks"]))
                )
            return nn.Sequential(
                *(
                    DiNATBlock(
                        spec["channels"],
                        spec["heads"],
                        dilation,
                        config["layer_norm_eps"],
                    )
                    for dilation in spec["dilations"]
                )
            )

        self.level3 = stack("deep")
        self.up3_to_2 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU()
        )
        self.skip2_projection = nn.Conv2d(128, 64, 1)
        self.level2 = stack("middle")
        self.up2_to_1 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU()
        )
        self.skip1_projection = nn.Conv2d(64, 32, 1)
        self.level1 = stack("shallow")
        self.output = nn.Conv2d(32, 3, 3, padding=1)

    def forward(self, deepest, first, second):
        x = self.up3_to_2(self.level3(deepest))
        x = self.skip2_projection(torch.cat((x, second), dim=1))
        x = self.up2_to_1(self.level2(x))
        x = self.skip1_projection(torch.cat((x, first), dim=1))
        return self.output(self.level1(x))

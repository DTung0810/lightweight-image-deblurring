import torch
from torch import nn

from deblur.models.dinat import DiNATBlock
from deblur.models.resblock import ResBlock
from deblur.models.stage import RestorationStage


class DeblurNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.get("attention_swap"):
            raise ValueError(
                "The archived attention_swap graph requires its original code"
            )
        self.stages = nn.ModuleList(
            RestorationStage(config) for _ in range(config["stages"])
        )

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3 or any(n % 4 or n == 0 for n in x.shape[-2:]):
            raise ValueError(
                "Expected NCHW RGB with positive spatial dimensions divisible by 4"
            )
        for stage in self.stages:
            x = stage(x)
        return x


def build_model(recipe, *, convolution=None):
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(recipe["training"]["seed"])
        model = DeblurNet(recipe["model"]).float()
    if convolution is not None:
        for block in model.modules():
            if isinstance(block, ResBlock) and convolution["backend"] != "torch":
                block.convolution = convolution
            if isinstance(block, DiNATBlock):
                block.dmfn.linear_pointwise = convolution["dmfn_pointwise"]
                block.fused_norm = convolution["fused_norm"]
    return model

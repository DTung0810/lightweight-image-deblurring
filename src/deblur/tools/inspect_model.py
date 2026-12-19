import copy
from pathlib import Path

import torch

from deblur.config import expected_parameter_count, resolve_recipe
from deblur.data.transforms import inference_pad
from deblur.io import write_json
from deblur.models.network import build_model


def inspect_model(experiment, target=None):
    from deblur.config import EXPERIMENTS

    if target is None:
        target = (
            Path("audit/architecture_validation.json")
            if experiment == "baseline"
            else Path("outputs/checks") / f"architecture_{experiment}.json"
        )
    report = {"variants": {}}
    variants = EXPERIMENTS if experiment == "baseline" else (experiment,)
    for variant in variants:
        recipe = resolve_recipe(variant, "formal")
        model = build_model(recipe)
        parameters = sum(parameter.numel() for parameter in model.parameters())
        expected = expected_parameter_count(recipe["model"])
        if parameters != expected:
            raise ValueError(f"{variant}: {parameters} parameters, expected {expected}")
        layer_parameters = [
            {"name": name, "shape": list(tensor.shape), "parameters": tensor.numel()}
            for name, tensor in model.named_parameters()
        ]
        model = copy.deepcopy(model).to("meta")
        stage_ids = [{id(p) for p in stage.parameters()} for stage in model.stages]
        independent = sum(map(len, stage_ids)) == len(set().union(*stage_ids))
        if not independent:
            raise ValueError("Unexpected shared parameters between stages")
        shapes, calls = [], []
        hooks = []
        for stage in model.stages:
            for part in (stage.encoder, stage.decoder):
                hooks.append(
                    part.register_forward_hook(
                        lambda module, arguments, output: calls.append(
                            (
                                id(module),
                                list(arguments[0].shape),
                                [list(item.shape) for item in output]
                                if isinstance(output, tuple)
                                else list(output.shape),
                            )
                        )
                    )
                )
        try:
            for h, w in ((256, 256), (256, 320), (720, 1280), (253, 317)):
                calls.clear()
                src = torch.empty(1, 3, h, w, device="meta")
                result = model(inference_pad(src))[..., :h, :w]
                if result.shape != src.shape:
                    raise ValueError("Shape audit failed")
                calls_per_module = 1 if variant == "rotation0" else 2
                expected_calls = [
                    id(part)
                    for stage in model.stages
                    for part in (stage.encoder, stage.decoder)
                    for _ in range(calls_per_module)
                ]
                if [call[0] for call in calls] != expected_calls:
                    raise ValueError("Module reuse audit failed")
                shapes.append(
                    {
                        "input": list(src.shape),
                        "output": list(result.shape),
                        "routing": [call[1:] for call in calls],
                    }
                )
        finally:
            for hook in hooks:
                hook.remove()
        report["variants"][variant] = {
            "parameters": parameters,
            "shapes": shapes,
            "parameter_details": layer_parameters,
            "stage_independence": independent,
            "shared_branches": True,
            "decisions": recipe["assumptions"],
        }
    report["scope"] = "CPU construction and meta shape audit"
    write_json(target, report)
    return target

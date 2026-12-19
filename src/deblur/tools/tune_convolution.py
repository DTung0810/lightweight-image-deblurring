"""Time deterministic cuDNN plans and the separate Winograd candidate."""

from functools import partial
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

from deblur.io import unique_id, write_json
from deblur.models import convolution_cudnn
from deblur.models.convolution_policy import (
    DIRECTIONS,
    PLAN_SCHEMA,
    shape_key,
    shapes_for,
)
from deblur.models.convolution_winograd import winograd_convolution
from deblur.provenance import configure_torch


def _time(operation):
    for _ in range(4):
        operation()
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    torch.cuda.synchronize()
    raw = []
    for _ in range(20):
        start.record()
        operation()
        end.record()
        end.synchronize()
        raw.append(start.elapsed_time(end) / 1000)
    return {
        "median_seconds": median(raw),
        "p95_seconds": sorted(raw)[18],
        "raw_seconds": raw,
    }


def _selected(reference, tested):
    return (
        tested["median_seconds"] < reference["median_seconds"]
        and tested["p95_seconds"] < reference["p95_seconds"]
    )


def _direction(device, shape, name, reference, args, limit):
    expected = reference()
    baseline = _time(reference)
    report = {"torch": baseline, "candidates": []}
    best, best_seconds = None, baseline["median_seconds"]
    for spec in convolution_cudnn.candidates(device, shape, name):
        row = {"spec": spec}
        report["candidates"].append(row)
        try:
            size = convolution_cudnn.workspace_size(device, shape, name, spec)
            row["workspace_bytes"] = size
            if size > limit:
                row["result"] = "workspace_limit"
                continue
            run = partial(convolution_cudnn.execute, name, shape, *args, spec, limit)
            actual = run()
            row["max_abs_error"] = (actual - expected).abs().max().item()
            torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-3)
            timings = _time(run)
            row["timings"] = timings
            if (
                _selected(baseline, timings)
                and timings["median_seconds"] < best_seconds
            ):
                best, best_seconds = spec, timings["median_seconds"]
        except (convolution_cudnn.CudnnError, AssertionError) as error:
            row["error"] = str(error)
    report["selected"] = best
    return report


def _winograd(x, w, bias, grad):
    def step(forward):
        result = forward(x, w, bias)
        gradients = torch.autograd.grad(result, (x, w, bias), grad)
        return result, *gradients

    reference = partial(step, lambda x, w, b: F.conv2d(x, w, b, padding=1))
    candidate = partial(step, winograd_convolution)
    expected = reference()
    actual = candidate()
    result = {
        "max_abs_errors": [(a - b).abs().max().item() for a, b in zip(actual, expected)]
    }
    try:
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, atol=2e-4, rtol=1e-3)
    except AssertionError as error:
        return {**result, "error": str(error)}
    return {**result, "torch": _time(reference), "winograd": _time(candidate)}


def _shape(device, shape, limit, generator):
    c = shape[1]
    x = (
        torch.randn(shape, device=device, generator=generator)
        .contiguous(memory_format=torch.channels_last)
        .mul_(0.25)
        .requires_grad_()
    )
    weight = (
        torch.randn((c, c, 3, 3), device=device, generator=generator)
        .contiguous(memory_format=torch.channels_last)
        .mul_(0.025)
        .requires_grad_()
    )
    bias = torch.zeros(c, device=device, requires_grad=True)
    dy = (
        torch.randn(shape, device=device, generator=generator)
        .contiguous(memory_format=torch.channels_last)
        .mul_(0.005)
    )
    oracles = (
        partial(F.conv2d, x.detach(), weight.detach(), padding=1),
        partial(torch.nn.grad.conv2d_input, shape, weight.detach(), dy, padding=1),
        partial(torch.nn.grad.conv2d_weight, x.detach(), weight.shape, dy, padding=1),
    )
    args = ((x, weight, None), (None, weight, dy), (x, None, dy))
    with torch.no_grad():
        measurements = {
            name: _direction(device, shape, name, reference, tensors, limit)
            for name, reference, tensors in zip(DIRECTIONS, oracles, args)
        }
    return {**measurements, "full_winograd": _winograd(x, weight, bias, dy)}


def tune_convolution(machine, channels):
    device = configure_torch(machine)
    limit = machine["convolution"]["workspace_mib"] * 2**20
    gen = torch.Generator(device=device).manual_seed(100)
    root = (
        Path(machine["paths"]["output_root"])
        / "benchmarks"
        / f"conv_tuning_{unique_id()}"
    )
    root.mkdir(parents=True)
    rows = {}
    for shape in shapes_for(channels):
        key = shape_key(shape)
        rows[key] = _shape(device, shape, limit, gen)
        print(f"Measured ResBlock convolution {key}", flush=True)
        write_json(root / "measurements.json", rows)
    path = root / "cudnn_plan.json"
    write_json(
        path,
        {
            "schema": PLAN_SCHEMA,
            "gpu_uuid": str(torch.cuda.get_device_properties(device).uuid),
            "cudnn_version": str(torch.backends.cudnn.version()),
            "workspace_bytes": limit,
            "plans": {
                key: {name: item[name]["selected"] for name in DIRECTIONS}
                for key, item in rows.items()
            },
        },
    )
    return path, True

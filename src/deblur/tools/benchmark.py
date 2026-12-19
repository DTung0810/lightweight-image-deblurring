"""Measure the real formal workload in an independent benchmark directory."""

import math
import subprocess
import time
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from threading import Thread

import numpy as np
import torch
from torch.utils.data import DataLoader

from deblur.config import expected_parameter_count, resolve_recipe, scientific_identity
from deblur.data.dataset import PairedDataset
from deblur.data.sampler import EpochBatchSampler, epoch_permutation
from deblur.engine.checkpoint import capture_rng, cpu_snapshot, read_state, write_state
from deblur.engine.trainer import build_optimizer, data_inputs, training_update
from deblur.evaluation.metrics import score_image
from deblur.evaluation.runner import evaluate, restore_native
from deblur.io import digest, unique_id, write_json
from deblur.models.network import build_model
from deblur.provenance import collect, configure_torch
from deblur.tools.doctor import REQUIRED_CHECKS, report


def _timings(raw):
    return {
        "raw_seconds": raw,
        "median_seconds": float(np.median(raw)),
        "p95_seconds": float(np.quantile(raw, 0.95)),
    }


def _gpu_memory(device):
    free, total = torch.cuda.mem_get_info(device)
    return {
        "free_bytes": free,
        "total_bytes": total,
        "max_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "max_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


def _timed_cuda(device, operation):
    torch.cuda.synchronize(device)
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    wall = time.monotonic()
    start.record()
    result = operation()
    end.record()
    torch.cuda.synchronize(device)
    return result, time.monotonic() - wall, start.elapsed_time(end) / 1000


@contextmanager
def _driver_memory_samples(gpu_uuid):
    gpu = gpu_uuid if gpu_uuid.startswith("GPU-") else f"GPU-{gpu_uuid}"
    command = [
        "nvidia-smi",
        "-i",
        gpu,
        "--query-gpu=memory.free",
        "--format=csv,noheader,nounits",
        "--loop-ms=100",
    ]
    samples = []
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
    ) as process:

        def sample():
            for line in process.stdout:
                value = line.strip()
                if value.isdecimal():
                    samples.append(int(value) * 2**20)

        worker = Thread(target=sample)
        worker.start()
        try:
            yield samples
        finally:
            process.terminate()
            worker.join()


def benchmark(machine, experiment, *, trace=False):
    recipe = resolve_recipe(experiment, "formal")
    device = configure_torch(machine)
    execution = collect(device, machine=machine)
    data = data_inputs(machine, recipe)
    root = (
        Path(machine["paths"]["output_root"])
        / "benchmarks"
        / f"{experiment}_{unique_id()}"
    )
    root.mkdir(parents=True)
    coverage = {
        "experiments": [experiment],
        "scientific_hashes": {experiment: scientific_identity(recipe, data.hashes)},
        "manifest_hashes": data.hashes,
    }
    notes = {
        "command": f"deblur benchmark --experiment {experiment}"
        + (" --trace" if trace else ""),
        "benchmark_path": str(root),
    }
    checks = {
        gate: dict.fromkeys(REQUIRED_CHECKS[gate], "NOT_RUN")
        for gate in ("G2", "G3", "G4")
    }
    error = None
    monitor = ExitStack()
    driver_samples = []
    try:
        model = build_model(recipe, convolution=execution["resblock_convolution"]).to(
            device, memory_format=torch.channels_last
        )
        optimizer, scheduler = build_optimizer(model, recipe)
        count = sum(p.numel() for p in model.parameters())
        if count != expected_parameter_count(recipe["model"]):
            raise ValueError("Parameter count does not match the graph")
        shared_ids = [{id(p) for p in stage.parameters()} for stage in model.stages]
        if len(set().union(*shared_ids)) != sum(map(len, shared_ids)):
            raise ValueError("Stages unexpectedly share parameters")
        branch_batches = {}

        def record_branch_batch(module, args):
            branch_batches.setdefault(id(module), []).append(args[0].shape[0])

        hooks = [
            part.register_forward_pre_hook(record_branch_batch)
            for stage in model.stages
            for part in (stage.encoder, stage.decoder)
        ]
        model.train()
        dataset = PairedDataset(
            data.roots["gopro_train"], data.records["gopro_train"], epoch=0
        )
        permutation = epoch_permutation(0, len(dataset))
        workers = torch.Generator().manual_seed(100)
        loader = DataLoader(
            dataset,
            batch_sampler=EpochBatchSampler(permutation, 0, 4),
            generator=workers,
            **machine["loader"],
        )
        iterator = iter(loader)
        driver_samples = monitor.enter_context(
            _driver_memory_samples(execution["gpu"]["uuid"])
        )

        def update(batch, expected):
            blur, sharp, ids = batch
            if tuple(blur.shape) != (expected, 3, 256, 256):
                raise ValueError("Wrong benchmark training workload")
            return training_update(
                model, optimizer, blur, sharp, ids, device, recipe["training"]
            )

        for step in range(5):
            update(next(iterator), 4)
            if step == 0:
                for hook in hooks:
                    hook.remove()
                expected = [4] if experiment == "rotation0" else [8]
                if len(branch_batches) != 2 * len(model.stages) or any(
                    sizes != expected for sizes in branch_batches.values()
                ):
                    raise ValueError("Branches did not reuse encoder/decoder modules")
                notes["internal_encoder_decoder_batches"] = expected
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        raw, compute, data_wait, batch4_memory = [], [], [], []
        start_free = _gpu_memory(device)
        for _ in range(100):
            start = time.monotonic()
            batch = next(iterator)
            data_wait.append(time.monotonic() - start)
            torch.cuda.reset_peak_memory_stats(device)
            _, elapsed, cuda = _timed_cuda(device, partial(update, batch, 4))
            raw.append(elapsed + data_wait[-1])
            compute.append(cuda)
            batch4_memory.append(_gpu_memory(device))
        last_items = [dataset[index] for index in permutation[-3:]]
        tail = (
            *(torch.stack([item[index] for item in last_items]) for index in range(2)),
            tuple(item[2] for item in last_items),
        )
        torch.cuda.reset_peak_memory_stats(device)
        _, batch3_first, _ = _timed_cuda(device, partial(update, tail, 3))
        for _ in range(4):
            update(tail, 3)
        batch3_wall, batch3_gpu = [], []
        for _ in range(10):
            _, wall, gpu = _timed_cuda(device, partial(update, tail, 3))
            batch3_wall.append(wall)
            batch3_gpu.append(gpu)
        batch3_seconds = sum(batch3_wall) / len(batch3_wall)
        batch3_memory = _gpu_memory(device)
        tensors = [
            *(p.detach() for p in model.parameters()),
            *(p.grad for p in model.parameters()),
        ]
        tensors.extend(
            value
            for state in optimizer.state.values()
            for value in state.values()
            if isinstance(value, torch.Tensor)
        )
        if any(
            tensor is None or not torch.isfinite(tensor).all().item()
            for tensor in tensors
        ):
            raise FloatingPointError("Nonfinite gradients or Adam state")
        end_memory = _gpu_memory(device)
        for key in ("max_allocated_bytes", "max_reserved_bytes"):
            end_memory[key] = max(
                end_memory[key], *(memory[key] for memory in batch4_memory)
            )
        notes["training"] = {
            "warmup": 5,
            "updates": len(raw),
            "end_to_end": _timings(raw),
            "cuda_compute_window": _timings(compute),
            "data_wait": _timings(data_wait),
            "images_per_second": 4 * len(raw) / sum(raw),
            "parameter_count": count,
            "start_memory": start_free,
            "batch4_memory_per_update": batch4_memory,
            "minimum_free_bytes": min(
                item["free_bytes"]
                for item in (*batch4_memory, batch3_memory, end_memory)
            ),
            "batch3": {
                "warmup": 5,
                "updates": len(batch3_wall),
                "first_update_seconds": batch3_first,
                "update_seconds_without_data_wait": batch3_seconds,
                "cuda_compute_window_seconds": sum(batch3_gpu) / len(batch3_gpu),
                "end_to_end": _timings(batch3_wall),
                "cuda_compute_window": _timings(batch3_gpu),
                "memory": batch3_memory,
            },
            "end_memory": end_memory,
        }
        checks["G2"] = dict.fromkeys(REQUIRED_CHECKS["G2"], "PASS")
        del iterator, loader, tensors
        notes["inference"], notes["evaluation"] = {}, {}
        model.eval()
        torch.cuda.empty_cache()
        for name in ("gopro_test", "hide_test"):
            records = data.records[name]
            samples = PairedDataset(data.roots[name], records)
            representatives = {}
            for index, record in enumerate(records):
                shape = record["height"], record["width"]
                representatives.setdefault(shape, index)
            raw_shapes = []
            for shape, index in sorted(representatives.items()):
                image, target, sample_id = samples[index]
                image = image.unsqueeze(0).to(device, memory_format=torch.channels_last)
                torch.cuda.reset_peak_memory_stats(device)
                restore_native(model, image)
                warm_memory = _gpu_memory(device)
                times = []
                for _ in range(3):
                    restored, wall, gpu = _timed_cuda(
                        device, partial(restore_native, model, image)
                    )
                    if tuple(restored.shape[-2:]) != shape:
                        raise ValueError("Inference changed native shape")
                    times.append((wall, gpu))
                scores, reasons = score_image(
                    restored.clamp(0, 1).cpu(), target.unsqueeze(0)
                )
                if reasons or any(
                    value is None or (not math.isfinite(value) and key != "psnr")
                    for key, value in scores.items()
                ):
                    raise ValueError(
                        f"Evaluation metrics invalid for {sample_id}: {reasons}"
                    )
                raw_shapes.append(
                    {
                        "shape": shape,
                        "sample_id": sample_id,
                        "warmup_memory": warm_memory,
                        "timing": _timings([pair[0] for pair in times]),
                        "cuda": _timings([pair[1] for pair in times]),
                        "memory": _gpu_memory(device),
                    }
                )
                del restored, image
            notes["inference"][name] = raw_shapes
            _, summary = evaluate(
                model,
                data.roots[name],
                records[:3],
                root,
                name.split("_")[0],
                {"benchmark": True},
                recipe["evaluation"],
                data.hashes[name],
                device,
                purpose="benchmark",
                execution_fingerprint=digest(execution),
                cache_root=machine["paths"]["cache_root"],
            )
            if not summary["benchmark_valid"]:
                raise ValueError(f"Benchmark evaluation failed for {name}")
            notes["evaluation"][name] = summary
        checks["G3"] = dict.fromkeys(REQUIRED_CHECKS["G3"], "PASS")
        model.train()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        _, elapsed, cuda = _timed_cuda(device, partial(update, batch, 4))
        returned = _gpu_memory(device)
        notes["training"]["after_inference"] = {
            "update_seconds_without_data_wait": elapsed,
            "cuda_compute_window_seconds": cuda,
            "memory": returned,
        }
        notes["training"]["minimum_free_bytes"] = min(
            notes["training"]["minimum_free_bytes"], returned["free_bytes"]
        )
        saves, loads = [], []
        for index in range(3):
            path = root / f"checkpoint_benchmark_{index}.pt"
            start = time.monotonic()
            write_state(
                path,
                {
                    "model": cpu_snapshot(model.state_dict()),
                    "optimizer": cpu_snapshot(optimizer.state_dict()),
                    "scheduler": scheduler.state_dict(),
                    "permutation": torch.from_numpy(permutation),
                    "rng": capture_rng(workers),
                    "manifest_hashes": data.hashes,
                },
            )
            saves.append(time.monotonic() - start)
            start = time.monotonic()
            if "optimizer" not in read_state(path):
                raise ValueError("Checkpoint benchmark load failed")
            loads.append(time.monotonic() - start)
            path.unlink()
        notes["checkpoint_save"] = _timings(saves)
        notes["checkpoint_load"] = _timings(loads)
        notes["checkpoint_save_p95_seconds"] = notes["checkpoint_save"]["p95_seconds"]
        epochs = recipe["budget"]["epochs"]
        full_eval_count = epochs // recipe["budget"]["evaluation_every"]
        full_batches = len(dataset) // recipe["training"]["batch_size"]
        train_seconds = epochs * (
            full_batches * (sum(raw) / len(raw))
            + batch3_seconds
            + sum(data_wait) / len(data_wait)
        )
        eval_seconds = sum(
            item["evaluation_seconds"]
            / item["num_images"]
            * len(data.records[name])
            * (full_eval_count if name == "gopro_test" else 1)
            for name, item in notes["evaluation"].items()
        )
        interval = machine["checkpoint"]["every_n_seconds"]
        saves_over_workload = math.ceil(train_seconds / interval) if interval else 0
        saves_at_boundaries = 2 * (full_eval_count + 1) + 3
        save_seconds = (saves_over_workload + saves_at_boundaries) * (
            sum(saves) / len(saves)
        )
        notes.update(
            formal_epochs=epochs,
            formal_gopro_evaluations=full_eval_count,
            formal_hide_evaluations=1,
            formal_estimate_seconds=train_seconds + eval_seconds + save_seconds,
        )
        if trace:
            monitor.close()
            from torch.profiler import ProfilerActivity, profile

            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            ) as profiler:
                for _ in range(3):
                    update(batch, 4)
                torch.cuda.synchronize(device)
            trace_path = root / "train_trace.json"
            profiler.export_chrome_trace(str(trace_path))
            notes["training_trace"] = str(trace_path)
        checks["G4"] = dict.fromkeys(REQUIRED_CHECKS["G4"], "PASS")
    except Exception as cause:
        error = str(cause)
        notes["error"] = error
        first = next(
            gate for gate, values in checks.items() if set(values.values()) != {"PASS"}
        )
        checks[first]["workload"] = "FAIL"
    finally:
        monitor.close()
    notes["driver_free_memory"] = {
        "sample_interval_ms": 100,
        "samples_bytes": driver_samples,
        "minimum_free_bytes": min(driver_samples) if driver_samples else None,
    }
    if error is None and not driver_samples:
        error = "No driver VRAM samples were collected"
        notes["error"] = error
        checks["G4"]["memory"] = "FAIL"
    evidence = {
        gate: str(
            report(
                machine,
                gate,
                execution,
                outcomes,
                details=notes,
                coverage=coverage,
                command=notes["command"],
            )
        )
        for gate, outcomes in checks.items()
    }
    output = root / "benchmark.json"
    write_json(
        output,
        {
            "experiment": experiment,
            "execution_fingerprint": digest(execution),
            "attention": execution["attention"],
            "reports": evidence,
            "error": error,
            "results": notes,
        },
    )
    return output, error is None

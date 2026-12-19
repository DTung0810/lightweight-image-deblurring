"""Rebuild trajectories from a published checkpoint and its committed journal spans."""

import math
from pathlib import Path

from deblur.config import load_yaml
from deblur.engine.run_store import RunStore
from deblur.evaluation.metrics import NAMES, decode_score
from deblur.io import (
    file_hash,
    publication_lock,
    read_json,
    within,
    write_csv,
    write_json,
)

METRIC_LABELS = {
    "psnr": "PSNR (dB)",
    "ssim": "SSIM3D",
    "ms_ssim": "MS-SSIM",
    "vif": "VIF",
    "mse": "MSE (0–255 squared)",
}
EPOCH_COLUMNS = (
    "run_id",
    "experiment",
    "seed",
    "epoch",
    "global_step_end",
    "updates",
    "samples",
    "pixel_loss_mean",
    "fft_loss_raw_mean",
    "fft_loss_weighted_mean",
    "total_loss_mean",
    "lr_used",
    "lr_next",
    "train_seconds",
    "eval_seconds",
    "checkpoint_seconds",
    "cumulative_train_seconds",
    "cumulative_gpu_allocated_seconds_at_epoch",
    "images_per_second",
    "steps_per_second",
    "peak_allocated_bytes",
    "peak_reserved_bytes",
    "attempt_count",
    "history_source_checkpoint_id",
    "gpu_allocation_lower_bound",
)
EVAL_COLUMNS = (
    "experiment",
    "run_id",
    "epoch",
    "global_step",
    "checkpoint_id",
    "evaluation_id",
    "dataset_hash",
    "protocol_hash",
    "num_images",
    *NAMES,
    "best_psnr_so_far",
    "best_checkpoint_id",
    "best_epoch",
    "cumulative_train_seconds",
    "cumulative_gpu_allocated_seconds_at_eval",
    "evaluation_seconds",
    "status",
    "all_images_processed",
    "benchmark_valid",
    "diagnostic_reason",
    "gpu_allocation_lower_bound",
)


def _evaluations(run, run_meta, manifest):
    rows = []
    for item in manifest["evaluations"]:
        path = within(run, item["path"])
        summary_path, evaluation_path = path / "summary.json", path / "evaluation.json"
        if (
            file_hash(summary_path) != item["summary_sha256"]
            or file_hash(evaluation_path) != item["evaluation_sha256"]
        ):
            raise ValueError(f"Committed evaluation checksum mismatch: {path}")
        summary = read_json(summary_path)
        evaluation = read_json(evaluation_path)
        best = item["best"]
        if summary["status"] != item["status"] or (
            rows and item["epoch"] <= rows[-1]["epoch"]
        ):
            raise ValueError("Noncanonical scheduled evaluation")
        rows.append(
            {
                "experiment": run_meta["experiment"],
                "run_id": run_meta["run_id"],
                "epoch": item["epoch"],
                "global_step": item["global_step"],
                "checkpoint_id": evaluation["checkpoint"]["checkpoint_id"],
                "evaluation_id": summary["evaluation_id"],
                "dataset_hash": evaluation["dataset_hash"],
                "protocol_hash": evaluation["protocol_hash"],
                "num_images": summary["num_images"],
                **{name: decode_score(summary["means"][name]) for name in NAMES},
                "best_psnr_so_far": decode_score(best["psnr"]) if best else None,
                "best_checkpoint_id": best["checkpoint_id"] if best else None,
                "best_epoch": best["epoch"] if best else None,
                "cumulative_train_seconds": item["cumulative_train_seconds"],
                "cumulative_gpu_allocated_seconds_at_eval": item[
                    "cumulative_gpu_allocated_seconds"
                ],
                "evaluation_seconds": summary["evaluation_seconds"],
                "status": summary["status"],
                "all_images_processed": summary["all_images_processed"],
                "benchmark_valid": summary["benchmark_valid"],
                "diagnostic_reason": summary.get("diagnostic_reason"),
                "gpu_allocation_lower_bound": item["gpu_allocation_lower_bound"],
            }
        )
    return rows


def _epochs(store, lineage, manifest, recipe):
    columns = ("pixel_loss", "fft_loss_raw", "fft_loss_weighted", "total_loss")
    aggregates = (
        "pixel_loss_mean",
        "fft_loss_raw_mean",
        "fft_loss_weighted_mean",
        "total_loss_mean",
    )
    events = iter(store.records(lineage, "epoch_events"))
    current = next(events, None)
    sums, sample_count, step_count, epoch, global_step = [0.0] * 4, 0, 0, 1, 0
    attempts = set()
    batch_size = recipe["training"]["batch_size"]
    expected = recipe["budget"]["train_limit"] or recipe["data"]["gopro"]["train_count"]
    has_fft = recipe["training"]["lambda_fft"] != 0
    for step in store.records(lineage, "train_steps"):
        actual = step["batch_size_actual"]
        global_step += 1
        if (
            global_step != step["global_step"]
            or step["epoch_index"] != epoch - 1
            or actual != min(batch_size, expected - sample_count)
            or step["next_sample_position"] != sample_count + actual
        ):
            raise ValueError(
                f"Invalid committed training history at global step {global_step}"
            )
        sample_count += actual
        step_count += 1
        attempts.add(step["attempt_id"])
        for index, key in enumerate(columns):
            value = step[key]
            if value is not None:
                sums[index] += value * actual
            elif key != "fft_loss_raw" or has_fft:
                raise ValueError(f"Missing committed loss at global step {global_step}")
        if sample_count < expected:
            continue
        if current is not None and current["epoch"] == epoch:
            if (current["global_step_end"], current["updates"], current["samples"]) != (
                global_step,
                step_count,
                expected,
            ):
                raise ValueError(f"Invalid completed epoch counts at epoch {epoch}")
            for index, key in enumerate(aggregates):
                if key == "fft_loss_raw_mean" and not has_fft:
                    if current[key] is not None:
                        raise ValueError(
                            "Raw FFT loss should be unset when its weight is zero"
                        )
                elif not math.isclose(
                    current[key], sums[index] / expected, rel_tol=1e-12, abs_tol=1e-12
                ):
                    raise ValueError(f"Invalid {key} at epoch {epoch}")
            yield {key: current.get(key) for key in EPOCH_COLUMNS} | {
                "attempt_count": len(attempts),
                "history_source_checkpoint_id": manifest["checkpoint_id"],
            }
            current = next(events, None)
        elif global_step != manifest["global_step"] or manifest["phase"] not in (
            "EPOCH_FINALIZE_PENDING",
            "EVAL_PENDING",
        ):
            raise ValueError(f"Missing committed epoch event at epoch {epoch}")
        epoch += 1
        sums, sample_count, step_count = [0.0] * 4, 0, 0
        attempts.clear()
    if global_step != manifest["global_step"] or current is not None:
        raise ValueError("Committed training history is incomplete")


def reconstruct(run):
    store = RunStore(run)
    run_meta = store.get_run()
    recipe = load_yaml(store.path / "config.resolved.yaml")
    pointer = store.pointer("latest")
    lineage = store.lineage(pointer["checkpoint_id"])
    path = store.path / "checkpoints" / pointer["checkpoint_id"] / "manifest.json"
    if file_hash(path) != pointer["manifest_sha256"]:
        raise ValueError("Latest checkpoint manifest failed verification")
    manifest = read_json(path)
    epochs, evaluations, errors = [], [], []
    try:
        epochs.extend(_epochs(store, lineage, manifest, recipe))
    except (OSError, ValueError, KeyError) as error:
        errors.append(f"history_incomplete: {error}")
    try:
        evaluations = _evaluations(store.path, run_meta, manifest)
    except (OSError, ValueError, KeyError) as error:
        errors.append(f"evaluation_history_incomplete: {error}")
    info = {
        "schema": "canonical_history_v1",
        "source_checkpoint": pointer["checkpoint_id"],
        "source_checkpoint_manifest_sha256": pointer["manifest_sha256"],
        "run_id": run_meta["run_id"],
        "experiment": run_meta["experiment"],
        "mode": run_meta["mode"],
        "completed_epochs": len(epochs),
        "history_complete": not errors,
        "errors": errors,
        "partial": (
            len(epochs) < recipe["budget"]["epochs"]
            or manifest["phase"] not in ("TRAINING_COMPLETE", "FINISHED")
        ),
        "evaluation_ids": [entry["evaluation_id"] for entry in evaluations],
        "lineage": [
            {"checkpoint_id": node["checkpoint_id"], "spans": node["spans"]}
            for node in lineage
        ],
    }
    return info, epochs, evaluations


def plot_run(run, *, blocking=True):
    destination = Path(run) / "reports/curves"
    with publication_lock(destination / ".plot.lock", blocking=blocking):
        return _plot_committed_run(run, destination)


def _plot_committed_run(run, destination):
    from deblur.reporting.figures import figure, overview

    info, epochs, evaluations = reconstruct(run)
    write_csv(destination / "epoch_history.csv", epochs, EPOCH_COLUMNS)
    write_csv(destination / "evaluation_history.csv", evaluations, EVAL_COLUMNS)
    eval_per_epoch = {row["epoch"]: row for row in evaluations}
    write_csv(
        destination / "training_curve.csv",
        [
            {
                "epoch": row["epoch"],
                "global_step": row["global_step_end"],
                "pixel_loss": row["pixel_loss_mean"],
                "total_loss": row["total_loss_mean"],
                "psnr": eval_per_epoch[row["epoch"]]["psnr"]
                if eval_per_epoch.get(row["epoch"], {}).get("benchmark_valid")
                else None,
            }
            for row in epochs
        ],
        ("epoch", "global_step", "pixel_loss", "total_loss", "psnr"),
    )
    descriptor = " · partial" if info["partial"] else ""
    title = f"{info['experiment']} · {info['mode']}{descriptor}\n{info['run_id']}"
    overview(destination, title, epochs, evaluations)
    epoch_x = [row["epoch"] for row in epochs]
    for stem, key, label in (
        ("loss_total", "total_loss_mean", "Mean total loss"),
        ("loss_pixel", "pixel_loss_mean", "Mean pixel L1 loss"),
        ("loss_fft", "fft_loss_raw_mean", "Mean raw FFT loss"),
        ("loss_fft_weighted", "fft_loss_weighted_mean", "Mean weighted FFT loss"),
        ("learning_rate", "lr_used", "Learning rate"),
        ("training_speed", "images_per_second", "Images/s"),
    ):
        figure(
            destination,
            stem,
            title,
            "Epoch",
            label,
            [(label, epoch_x, [r[key] for r in epochs])],
            steps=stem == "learning_rate",
            log=stem == "learning_rate" and bool(epochs),
        )
    for stem, label, keys, divisor in (
        (
            "gpu_memory",
            "PyTorch allocator memory (GiB)",
            ("peak_allocated_bytes", "peak_reserved_bytes"),
            2**30,
        ),
        (
            "training_time",
            "Cumulative time (hours)",
            ("cumulative_train_seconds", "cumulative_gpu_allocated_seconds_at_epoch"),
            3600,
        ),
    ):
        series = []
        for key in keys:
            series.append(
                (
                    key.replace("_", " "),
                    epoch_x,
                    [
                        None
                        if row[key] is None
                        or (
                            "allocated_seconds" in key
                            and row["gpu_allocation_lower_bound"]
                        )
                        else row[key] / divisor
                        for row in epochs
                    ],
                )
            )
        figure(destination, stem, title, "Epoch", label, series)
    eval_x = [row["epoch"] for row in evaluations]
    invalid = tuple(row["epoch"] for row in evaluations if not row["benchmark_valid"])
    for metric, label in METRIC_LABELS.items():
        figure(
            destination,
            metric,
            title,
            "Epoch",
            label,
            [
                (
                    "GoPro · scheduled evaluations",
                    eval_x,
                    [
                        row[metric] if row["benchmark_valid"] else None
                        for row in evaluations
                    ],
                )
            ],
            marked=True,
            gaps=invalid,
        )
    figure(
        destination,
        "best_psnr",
        title,
        "Epoch",
        "Best PSNR (dB)",
        [
            (
                "Running best",
                eval_x,
                [
                    row["best_psnr_so_far"] if row["benchmark_valid"] else None
                    for row in evaluations
                ],
            )
        ],
        steps=True,
        marked=True,
        gaps=invalid,
    )
    info["csv_sha256"] = {
        name: file_hash(destination / name)
        for name in (
            "epoch_history.csv",
            "evaluation_history.csv",
            "training_curve.csv",
        )
    }
    write_json(destination / "history_manifest.json", info)
    return info

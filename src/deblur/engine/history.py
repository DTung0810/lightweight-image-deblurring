"""Per-attempt journals and an immutable digest for each committed span."""

import hashlib
import os
from pathlib import Path

from deblur.io import canonical_bytes
from deblur.evaluation.metrics import decode_score


class History:
    def __init__(self, run, attempt, monitoring):
        self.run = Path(run)
        self.attempt = Path(attempt)
        self.offsets = {}
        self.streams = {}
        self.writer = None
        self.events = 0
        self.monitoring = monitoring
        if monitoring["tensorboard_enabled"]:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(str(self.attempt / "tensorboard"))

    def append(self, name, record):
        if name not in self.streams:
            self.streams[name] = (self.attempt / f"{name}.jsonl").open("ab")
        self.streams[name].write(canonical_bytes(record) + b"\n")

    def step(self, values):
        self.events += 1
        self.append("train_steps", values | {"event_sequence": self.events})
        if (
            self.writer
            and values["global_step"] % self.monitoring["tensorboard_step_interval"]
            == 0
        ):
            for key in (
                "pixel_loss",
                "fft_loss_raw",
                "fft_loss_weighted",
                "total_loss",
                "lr",
            ):
                if values[key] is not None:
                    self.writer.add_scalar(
                        f"train/step/{key}", values[key], values["global_step"]
                    )

    def epoch(self, values):
        self.append("epoch_events", values)
        if self.writer:
            for key in (
                "pixel_loss_mean",
                "fft_loss_raw_mean",
                "fft_loss_weighted_mean",
                "total_loss_mean",
                "lr_used",
            ):
                if values[key] is not None:
                    self.writer.add_scalar(
                        f"train/epoch/{key}", values[key], values["epoch"]
                    )
            for key in (
                "images_per_second",
                "steps_per_second",
                "peak_allocated_bytes",
                "peak_reserved_bytes",
                "cumulative_gpu_allocated_seconds_at_epoch",
            ):
                if values.get(key) is not None:
                    self.writer.add_scalar(
                        f"resource/{key}", values[key], values["epoch"]
                    )

    def evaluation(self, summary, epoch, best):
        if self.writer and summary["status"] == "completed_valid":
            for metric, payload in summary["means"].items():
                self.writer.add_scalar(
                    f"eval/gopro/{metric}", decode_score(payload), epoch
                )
            if best:
                self.writer.add_scalar(
                    "eval/gopro/best_psnr", decode_score(best["psnr"]), epoch
                )

    def frontier(self):
        self.flush()
        spans = []
        for name in ("train_steps", "epoch_events"):
            path = self.attempt / f"{name}.jsonl"
            if not path.exists():
                continue
            start = self.offsets.get(name, 0)
            with path.open("r+b") as stream:
                os.fsync(stream.fileno())
                stream.seek(start)
                content = stream.read()
                end = stream.tell()
            if content:
                spans.append(
                    {
                        "path": path.relative_to(self.run).as_posix(),
                        "start": start,
                        "end": end,
                        "sha256": hashlib.sha256(content).hexdigest(),
                        "kind": name,
                    }
                )
        return spans

    def committed(self, spans):
        for span in spans:
            self.offsets[span["kind"]] = span["end"]

    def flush(self):
        for stream in self.streams.values():
            stream.flush()
        if self.writer:
            self.writer.flush()

    def close(self):
        try:
            for stream in self.streams.values():
                stream.close()
        finally:
            self.streams.clear()
            if self.writer:
                self.writer.close()

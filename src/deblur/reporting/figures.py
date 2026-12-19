"""Headless figure publication from committed CSV-compatible records."""

import io
import math

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from deblur.io import atomic_bytes


def _number(value):
    return (
        value if isinstance(value, (float, int)) and math.isfinite(value) else math.nan
    )


def _plot_series(axis, xs, ys, label, *, steps=False, marked=False):
    axis.plot(
        [_number(x) for x in xs],
        [_number(y) for y in ys],
        label=label,
        drawstyle="steps-post" if steps else "default",
        marker="o" if marked else None,
        markersize=3,
    )
    finite = [
        value
        for value in ys
        if isinstance(value, (int, float)) and math.isfinite(value)
    ]
    if any(value == math.inf for value in ys):
        top = max(finite, default=1)
        for x, y in zip(xs, ys):
            if y == math.inf and math.isfinite(_number(x)):
                axis.annotate(
                    "+∞",
                    (x, top),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )


def _publish(figure, destination, stem):
    for format_name in ("png", "svg"):
        buffer = io.BytesIO()
        figure.savefig(buffer, format=format_name, dpi=300, bbox_inches="tight")
        atomic_bytes(destination / f"{stem}.{format_name}", buffer.getvalue())


def figure(
    destination,
    stem,
    title,
    x_label,
    y_label,
    series,
    *,
    steps=False,
    marked=False,
    gaps=(),
    log=False,
    references=(),
):
    graph, axis = plt.subplots(figsize=(7.6, 4.2), layout="constrained")
    try:
        for label, xs, ys in series:
            _plot_series(axis, xs, ys, label, steps=steps, marked=marked)
        for x in gaps:
            axis.axvline(
                x,
                color="#ae3a25",
                ls=":",
                lw=1,
                label="Invalid evaluation" if x == gaps[0] else None,
            )
        for label, value in references:
            axis.axhline(value, ls="--", lw=1, alpha=0.6, label=label)
        axis.set(title=title, xlabel=x_label, ylabel=y_label)
        if log:
            axis.set_yscale("log")
        axis.grid(alpha=0.24)
        if series or gaps or references:
            axis.legend(loc="best", fontsize=8)
        _publish(graph, destination, stem)
    finally:
        plt.close(graph)


def overview(destination, title, epochs, evaluations):
    graph, (loss, psnr) = plt.subplots(2, 1, figsize=(8, 6), layout="constrained")
    try:
        graph.suptitle(title)
        _plot_series(
            loss,
            [r["epoch"] for r in epochs],
            [r["total_loss_mean"] for r in epochs],
            "Total loss",
        )
        _plot_series(
            psnr,
            [r["epoch"] for r in evaluations],
            [r["psnr"] if r["benchmark_valid"] else None for r in evaluations],
            "GoPro PSNR",
            marked=True,
        )
        loss.set(xlabel="Epoch", ylabel="Mean training loss")
        psnr.set(xlabel="Epoch", ylabel="PSNR (dB)")
        for axis in (loss, psnr):
            axis.grid(alpha=0.24)
        _publish(graph, destination, "training_curve")
    finally:
        plt.close(graph)

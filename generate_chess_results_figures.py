#!/usr/bin/env python3
"""Generate publication-ready figures from the chess-results LaTeX tables.

The values are stored explicitly below so the script is self-contained. Tables
whose entries are all ``--`` are intentionally omitted. Outputs are written as
both PDF (for LaTeX) and PNG (for quick preview).

Usage:
    python generate_chess_results_figures.py
    python generate_chess_results_figures.py --output-dir figures --dpi 300
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "blue": "#3B6FB6",
    "orange": "#E58B3A",
    "green": "#3A9D70",
    "purple": "#8064A2",
    "gray": "#8A8F98",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "figure.titlesize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "errorbar.capsize": 3,
            "savefig.bbox": "tight",
        }
    )


def save_figure(fig: plt.Figure, output_dir: Path, stem: str, dpi: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.pdf")
    fig.savefig(output_dir / f"{stem}.png", dpi=dpi)
    plt.close(fig)


def add_bar_labels(ax: plt.Axes, containers, decimals: int = 2) -> None:
    for container in containers:
        labels = []
        for bar in container:
            value = bar.get_height()
            labels.append("" if np.isnan(value) else f"{value:.{decimals}f}")
        ax.bar_label(container, labels=labels, fontsize=7, padding=2)


def baseline_reproduction(output_dir: Path, dpi: int) -> None:
    """Paper-versus-ours comparison for baseline board and PV distances."""
    groups = ["RL v1", "RL v2", "Lichess"]
    metrics = {
        "Board distance — self": ([15.15, 12.12, 11.83], [16.19, 12.82, 11.80]),
        "Board distance — Lichess": ([14.34, 12.10, np.nan], [14.42, 12.12, np.nan]),
        "PV distance — self": ([0.76, 0.88, 0.95], [0.76, 0.90, 0.95]),
        "PV distance — Lichess": ([0.97, 0.97, np.nan], [0.97, 0.97, np.nan]),
    }

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    x = np.arange(len(groups))
    width = 0.36

    for ax, (title, (paper, ours)) in zip(axes.flat, metrics.items()):
        bars1 = ax.bar(x - width / 2, paper, width, label="Paper", color=COLORS["gray"])
        bars2 = ax.bar(x + width / 2, ours, width, label="Ours", color=COLORS["blue"])
        ax.set_title(title)
        ax.set_xticks(x, groups)
        ax.set_ylabel("Distance")
        ax.margins(y=0.18)
        add_bar_labels(ax, [bars1, bars2])

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Baseline reproduction: paper versus our implementation", y=0.995)
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955),
        ncol=2, frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    save_figure(fig, output_dir, "baseline_reproduction_distances", dpi)


def rl_diversity(output_dir: Path, dpi: int) -> None:
    """Board/PV diversity for supervised and reward-optimized models."""
    # Model family is encoded by color and the legend, so the tick labels only
    # need to identify the treatment. Short, two-line labels remain readable
    # even when the figure is scaled to a single paper column.
    labels = [
        "Supervised",
        "RL\n$\\lambda$=2",
        "RL\n$\\lambda$=5",
        "Supervised",
        "RL\n$\\lambda$=0",
        "RL\n$\\lambda$=2",
        "RL\n$\\lambda$=5",
    ]
    metrics = {
        "Board distance — self": (
            [13.019, 8.451, 8.693, 12.805, 12.065, 12.032, 11.067],
            [0.083, 0.039, 0.043, 0.081, 0.066, 0.061, 0.062],
        ),
        "Board distance — Lichess": (
            [12.216, 9.447, 9.382, 12.131, 12.409, 12.168, 11.520],
            [0.082, 0.036, 0.039, 0.078, 0.059, 0.058, 0.058],
        ),
        "PV distance — self": (
            [0.681, 0.825, 0.831, 0.739, 0.700, 0.731, 0.725],
            [0.013, 0.006, 0.006, 0.011, 0.011, 0.011, 0.010],
        ),
        "PV distance — Lichess": (
            [0.965, 0.977, 0.985, 0.959, 0.926, 0.934, 0.934],
            [0.005, 0.002, 0.002, 0.005, 0.006, 0.006, 0.005],
        ),
    }
    colors = [COLORS["blue"]] * 3 + [COLORS["orange"]] * 4
    x = np.arange(len(labels))
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.3))

    for ax, (title, (values, errors)) in zip(axes.flat, metrics.items()):
        bars = ax.bar(
            x, values, yerr=errors, color=colors, edgecolor="white", linewidth=0.5
        )
        ax.axvline(2.5, color="black", alpha=0.25, linewidth=0.8)
        ax.set_title(title)
        ax.set_ylabel("Distance")
        ax.set_xticks(x, labels, rotation=0, ha="center")
        ax.tick_params(axis="x", labelsize=8, pad=4)
        # Place each value above its error bar rather than directly on the bar.
        offset = 0.018 * max(values)
        for bar, value, error in zip(bars, values, errors):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + error + offset,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
        ax.margins(y=0.18)

    from matplotlib.patches import Patch

    fig.suptitle("Diversity after supervised training and reward optimization", y=0.995)
    fig.legend(
        [Patch(color=COLORS["blue"]), Patch(color=COLORS["orange"])],
        ["Elo", "Theme + Elo"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=2,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    save_figure(fig, output_dir, "rl_diversity_metrics", dpi)


def supervised_and_rl_results(output_dir: Path, dpi: int) -> None:
    """Legality, uniqueness, counter-intuitiveness, and Elo MAE."""
    labels = [
        "Supervised",
        "RL\n$\\lambda$=2",
        "RL\n$\\lambda$=5",
        "RL\n$\\lambda$=2",
        "RL\n$\\lambda$=5",
    ]
    metrics = {
        "Legal (%)": ([96.76, 98.91, 98.69, 99.78, 99.78], [0.25, 0.14, 0.16, 0.07, 0.06]),
        "Unique (%)": ([24.32, 65.29, 63.01, 28.94, 32.23], [0.59, 0.66, 0.67, 0.63, 0.65]),
        "Counter-intuitive, of unique (%)": (
            [1.52, 0.33, 0.25, 1.26, 1.23],
            [0.34, 0.10, 0.09, 0.29, 0.27],
        ),
        "Elo MAE": ([323, 497, 461, 272, 284], [14, 8, 9, 10, 10]),
    }
    colors = [COLORS["gray"], COLORS["blue"], COLORS["blue"], COLORS["orange"], COLORS["orange"]]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.0))

    for ax, (title, (values, errors)) in zip(axes.flat, metrics.items()):
        bars = ax.bar(
            x, values, yerr=errors, color=colors, edgecolor="white", linewidth=0.5
        )
        ax.set_title(title)
        ax.set_xticks(x, labels, rotation=0, ha="center")
        ax.tick_params(axis="x", labelsize=8, pad=4)
        ax.set_ylabel(title)
        # Use metric-specific spacing so labels sit just above the error bars
        # despite the very different percentage and Elo scales.
        if title == "Legal (%)":
            offset, formatter = 0.15, lambda value: f"{value:.2f}"
        elif title == "Unique (%)":
            offset, formatter = 1.0, lambda value: f"{value:.2f}"
        elif title == "Counter-intuitive, of unique (%)":
            offset, formatter = 0.06, lambda value: f"{value:.2f}"
        else:  # Elo MAE
            offset, formatter = 10.0, lambda value: f"{value:.0f}"

        for bar, value, error in zip(bars, values, errors):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + error + offset,
                formatter(value),
                ha="center",
                va="bottom",
                fontsize=7,
            )
        ax.margins(y=0.20)
        if title == "Legal (%)":
            ax.set_ylim(92, 101)

    from matplotlib.patches import Patch

    fig.suptitle("Effects of Elo-aligned reward optimization", y=0.995)
    fig.legend(
        [
            Patch(color=COLORS["gray"]),
            Patch(color=COLORS["blue"]),
            Patch(color=COLORS["orange"]),
        ],
        ["Elo supervised", "Elo RL", "Theme + Elo RL"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=3,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    save_figure(fig, output_dir, "supervised_and_rl_results", dpi)


def cfg_results(output_dir: Path, dpi: int) -> None:
    """CFG sweep for Elo-only and Theme+Elo models."""
    w = np.array([1.5, 2.0, 3.0])
    metrics = {
        "Legal (%)": (
            ([96.62, 96.58, 95.70], [0.46, 0.46, 0.51]),
            ([95.97, 95.15, 93.92], [0.50, 0.54, 0.60]),
        ),
        "Unique (%)": (
            ([19.50, 19.22, 19.75], [1.00, 1.00, 1.01]),
            ([22.38, 20.85, 20.55], [1.05, 1.03, 1.02]),
        ),
        "Counter-intuitive, of unique (%)": (
            ([1.71, 1.04, 1.94], [0.74, 0.59, 0.79]),
            ([1.71, 1.28, 1.78], [0.69, 0.62, 0.74]),
        ),
        "Elo MAE": (
            ([473, 420, 376], [40, 37, 33]),
            ([526, 457, 411], [36, 36, 32]),
        ),
    }
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.8), sharex=True)

    for ax, (title, (elo, theme_elo)) in zip(axes.flat, metrics.items()):
        for (values, errors), label, color, marker in [
            (elo, "Elo", COLORS["blue"], "o"),
            (theme_elo, "Theme + Elo", COLORS["orange"], "s"),
        ]:
            ax.errorbar(
                w,
                values,
                yerr=errors,
                label=label,
                color=color,
                marker=marker,
                markersize=5,
                linewidth=1.8,
                capsize=3,
            )
        ax.set_title(title)
        ax.set_ylabel(title)
        ax.set_xticks(w)
        ax.set_xlabel("CFG guidance scale $w$")
        # sharex=True suppresses top-row tick labels by default; explicitly
        # show the guidance-scale values on all four panels.
        ax.tick_params(axis="x", labelbottom=True)
        if title == "Legal (%)":
            ax.set_ylim(91.5, 98)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Effects of classifier-free guidance", y=0.995)
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955),
        ncol=2, frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    save_figure(fig, output_dir, "cfg_results", dpi)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    configure_style()
    baseline_reproduction(args.output_dir, args.dpi)
    rl_diversity(args.output_dir, args.dpi)
    supervised_and_rl_results(args.output_dir, args.dpi)
    cfg_results(args.output_dir, args.dpi)

    print(f"Wrote PDF and PNG figures to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

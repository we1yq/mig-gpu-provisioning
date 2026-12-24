from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import pandas as pd
import plot_progressive_churn_simulation as legacy_plot


ROOT = Path(__file__).resolve().parent
FIGURE_ROOT = ROOT / "figures"
E42_ROOT = ROOT / "results/industrial_transition_probe"
E43_ROOT = ROOT / "results/progressive_churn_simulation"

METHODS = ["ours", "affinity_first_parvagpu", "parvagpu_mig", "jormungandr"]
COLORS = {
    "ours": "#EF767A",
    "affinity_first_parvagpu": "#F2B134",
    "parvagpu_mig": "#48C0AA",
    "jormungandr": "#456990",
}
LABELS = {
    "ours": "SliceWise",
    "affinity_first_parvagpu": "Affinity",
    "parvagpu_mig": "Parva+Map",
    "jormungandr": "Jorm.",
}
LINESTYLES = {
    "ours": "-",
    "affinity_first_parvagpu": "--",
    "parvagpu_mig": "-.",
    "jormungandr": ":",
}
ZORDER = {"ours": 5, "affinity_first_parvagpu": 4, "parvagpu_mig": 3, "jormungandr": 2}
PANEL_SIZE = (3.35, 1.78)


def latest(root: Path) -> Path:
    return rp.quality_run()


def setup_matplotlib() -> Any:
    plt = legacy_plot.setup_matplotlib()
    plt.rcParams["legend.fontsize"] = 6.5
    return plt


def save(fig: Any, stem: str, plt: Any) -> None:
    legacy_plot.save_fig(fig, FIGURE_ROOT / stem, plt)


def clean_axis(ax: Any) -> None:
    ax.grid(axis="y", color="#D9DEE8", linewidth=0.42)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def finish_panel(fig: Any, *, lines: bool = False) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [
        Line2D([0], [0], color=COLORS[m], linestyle=LINESTYLES[m], linewidth=1.45)
        if lines else Patch(facecolor=COLORS[m], edgecolor="black", linewidth=0.24)
        for m in METHODS
    ]
    fig.legend(handles, [LABELS[m] for m in METHODS], ncol=4,
               loc="upper center", bbox_to_anchor=(0.55, 0.99), frameon=False,
               handlelength=1.1, handletextpad=0.28, columnspacing=0.65)
    fig.subplots_adjust(left=0.18, right=0.99, bottom=0.24, top=0.84)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for label in [*fig.legends, *[ax.yaxis.label for ax in fig.axes]]:
        box = label.get_window_extent(renderer)
        if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.width or box.y1 > fig.bbox.height:
            raise ValueError("Figure label or legend exceeds the fixed canvas")


def plot_grouped_bars(
    df: pd.DataFrame,
    *,
    column: str,
    ylabel: str,
    stem: str,
    percent: bool,
    plt: Any,
) -> None:
    import numpy as np
    from matplotlib.ticker import PercentFormatter

    order = [f"T{idx}" for idx in range(6)]
    grouped = df.groupby(["transition", "method"], as_index=False)[column].mean()
    pivot = grouped.pivot(index="transition", columns="method", values=column).reindex(order)
    x = np.arange(len(order))
    width = 0.18
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    for idx, method in enumerate(METHODS):
        offset = (idx - 1.5) * width
        ax.bar(
            x + offset,
            pivot[method].to_numpy(dtype=float),
            width=width,
            color=COLORS[method],
            edgecolor="black",
            linewidth=0.24,
        )
    ax.set_ylabel(ylabel, labelpad=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_xlim(-0.55, len(order) - 0.45)
    if percent:
        ax.set_ylim(0, 1.08)
        ax.set_yticks([0, 0.5, 1.0])
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    else:
        ymax = float(pivot.to_numpy(dtype=float).max())
        ax.set_ylim(0, ymax * 1.17)
    clean_axis(ax)
    finish_panel(fig)
    save(fig, stem, plt)


def plot_trajectory(e43: Path, plt: Any) -> None:
    epochs = pd.read_csv(e43 / "epoch_allocations.csv")
    sequence = pd.read_csv(e43 / "sequence.csv")
    seed = 71
    work = epochs[epochs["trace_seed"] == seed]
    seq = sequence[sequence["trace_seed"] == seed].sort_values("round")
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    for round_idx in seq[seq["event_type"] == "valley"]["round"].astype(int):
        ax.axvspan(round_idx + 1 - 0.43, round_idx + 1 + 0.43, color="#D9DEE8", alpha=0.55, linewidth=0)
    for method in reversed(METHODS):
        sub = work[work["method"] == method].sort_values("round")
        ax.plot(
            [0, * (sub["round"] + 1).tolist()],
            [0, *sub["gpu_count"].tolist()],
            color=COLORS[method],
            linestyle=LINESTYLES[method],
            linewidth=1.45,
            zorder=ZORDER[method],
        )
    ax.set_ylabel("Target GPUs", labelpad=1.0)
    ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    ax.set_xticklabels(["R1", "R3", "R5", "R7", "R9", "R11", "R13", "R15"])
    ax.set_xlabel("Planning round")
    ax.set_xlim(0, 15.45)
    ax.set_ylim(0, float(work["gpu_count"].max()) * 1.12)
    clean_axis(ax)
    finish_panel(fig, lines=True)
    save(fig, "section4_3_gpu_trajectory_seed71", plt)


def plot_edits(e43: Path, plt: Any) -> None:
    import numpy as np

    placements = pd.read_csv(e43 / "allocation_similarity.csv")
    placements["placement_edits"] = (
        placements["source_instances"] + placements["target_instances"]
        - 2 * placements["preserved_placements_mapped"]
    )
    summary = placements.groupby(["trace_seed", "method"], as_index=False)["placement_edits"].sum()
    samples = [
        summary[summary["method"] == method].sort_values("trace_seed")
        ["placement_edits"].to_numpy(dtype=float)
        for method in METHODS
    ]
    x = np.arange(len(METHODS))
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    boxes = ax.boxplot(
        samples, positions=x, widths=0.52, patch_artist=True,
        whis=(0, 100), showfliers=False,
        boxprops={"linewidth": 0.6},
        medianprops={"color": "black", "linewidth": 1.0},
        whiskerprops={"linewidth": 0.6}, capprops={"linewidth": 0.6},
    )
    for idx, (method, values) in enumerate(zip(METHODS, samples)):
        boxes["boxes"][idx].set_facecolor(COLORS[method])
        ax.scatter(idx + np.linspace(-0.12, 0.12, len(values)), values,
                   s=9, facecolors="white", edgecolors="black",
                   linewidths=0.45, zorder=4)
    ax.set_ylabel("Cumulative edits", labelpad=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(["SW", "Aff.", "Parva", "Jorm."])
    all_values = np.concatenate(samples)
    pad = (all_values.max() - all_values.min()) * 0.12
    ax.set_ylim(all_values.min() - pad, all_values.max() + pad)
    clean_axis(ax)
    finish_panel(fig)
    save(fig, "section4_3_placement_edits", plt)


def plot_legend(stem: str, plt: Any) -> None:
    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], color=COLORS[method], linestyle=LINESTYLES[method], linewidth=1.4)
        for method in METHODS
    ]
    fig, ax = plt.subplots(figsize=(3.35, 0.25))
    ax.axis("off")
    ax.legend(
        handles,
        [LABELS[method] for method in METHODS],
        ncol=4,
        loc="center",
        frameon=False,
        handlelength=1.15,
        handletextpad=0.28,
        columnspacing=0.65,
        borderaxespad=0,
    )
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    save(fig, stem, plt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e42-dir", type=Path, default=latest(E42_ROOT))
    parser.add_argument("--e43-dir", type=Path, default=latest(E43_ROOT))
    args = parser.parse_args()
    plt = setup_matplotlib()
    e42 = pd.read_csv(args.e42_dir / "summary.csv")
    plot_grouped_bars(
        e42,
        column="gpu_count",
        ylabel="Target GPUs",
        stem="section4_2_gpu_count",
        percent=False,
        plt=plt,
    )
    plot_grouped_bars(
        e42,
        column="preservation_rate",
        ylabel="Preservation",
        stem="section4_2_preservation",
        percent=True,
        plt=plt,
    )
    plot_trajectory(args.e43_dir, plt)
    plot_edits(args.e43_dir, plt)


if __name__ == "__main__":
    main()

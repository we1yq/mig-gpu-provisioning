from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parent
RESULT_ROOT = ROOT / "results/progressive_churn_simulation"
FIGURE_ROOT = ROOT / "figures"
FIGURE_PAD_IN = 0.01
FIGURE_DPI = 300
SINGLE_COL_WIDTH_IN = 3.35

METHODS = ["ours", "affinity_first_parvagpu", "parvagpu_mig", "jormungandr"]
BAR_ORDER = ["ours", "affinity_first_parvagpu", "parvagpu_mig", "jormungandr"]
PLOT_ORDER = ["jormungandr", "parvagpu_mig", "affinity_first_parvagpu", "ours"]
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
ZORDER = {
    "jormungandr": 2,
    "parvagpu_mig": 3,
    "affinity_first_parvagpu": 4,
    "ours": 5,
}


def latest_result_dir() -> Path:
    return Path((RESULT_ROOT / "latest_path.txt").read_text(encoding="utf-8").strip())


def setup_matplotlib() -> Any:
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT.parent / ".matplotlib-cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.8,
            "axes.labelsize": 7.8,
            "axes.titlesize": 7.8,
            "legend.fontsize": 7.1,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return plt


def save_fig(fig: Any, path: Path, plt: Any) -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=FIGURE_PAD_IN)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", pad_inches=FIGURE_PAD_IN, dpi=FIGURE_DPI)
    plt.close(fig)


def decorate_axis(ax: Any, max_round: int) -> None:
    ax.set_xlim(0, max_round)
    ax.set_xticks(list(range(0, max_round + 1, 2)))
    ax.grid(axis="y", color="#D9DEE8", linewidth=0.55)
    ax.grid(axis="x", color="#EEF2F7", linewidth=0.38)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def add_legend(ax: Any) -> None:
    ax.legend(
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.33),
        frameon=False,
        handlelength=1.25,
        handletextpad=0.35,
        columnspacing=0.7,
        borderaxespad=0.0,
    )


def add_one_row_legend(ax: Any) -> None:
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles,
        labels,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.30),
        frameon=False,
        handlelength=0.72,
        handletextpad=0.22,
        columnspacing=0.42,
        borderaxespad=0.0,
        prop={"size": 6.5},
    )


def plot_grouped_bar_by_round(
    rows: pd.DataFrame,
    plt: Any,
    *,
    value_col: str,
    ylabel: str,
    output_name: str,
) -> None:
    import numpy as np

    rounds = sorted(int(round_id) for round_id in rows["round"].unique())
    pivot = rows.pivot(index="round", columns="method", values=value_col).reindex(rounds)
    x = np.arange(len(rounds))
    width = 0.18
    fig, ax = plt.subplots(figsize=(SINGLE_COL_WIDTH_IN, 1.78))
    for idx, method in enumerate(BAR_ORDER):
        offset = (idx - (len(BAR_ORDER) - 1) / 2) * width
        ax.bar(
            x + offset,
            pivot[method].to_numpy(dtype=float),
            width=width,
            color=COLORS[method],
            edgecolor="black",
            linewidth=0.24,
            label=LABELS[method],
        )
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Planning round")
    ax.set_xticks(x)
    ax.set_xticklabels([str(round_id) for round_id in rounds])
    ax.set_xlim(-0.55, len(rounds) - 0.45)
    ymax = float(np.nanmax(pivot.to_numpy(dtype=float)))
    ax.set_ylim(0, max(8.0, ymax * 1.16))
    ax.grid(axis="y", color="#D9DEE8", linewidth=0.55)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    add_one_row_legend(ax)
    fig.subplots_adjust(left=0.18, right=0.99, bottom=0.24, top=0.74)
    save_fig(fig, FIGURE_ROOT / output_name, plt)


def plot_metric(epochs: pd.DataFrame, plt: Any, *, metric: str, ylabel: str, output_name: str) -> None:
    max_round = int(epochs["round"].max())
    fig, ax = plt.subplots(figsize=(SINGLE_COL_WIDTH_IN, 1.78))
    for method in PLOT_ORDER:
        sub = epochs[epochs["method"] == method].sort_values("round")
        ax.plot(
            sub["round"].to_numpy(dtype=float),
            sub[metric].to_numpy(dtype=float),
            drawstyle="steps-post",
            color=COLORS[method],
            linewidth=1.45,
            linestyle=LINESTYLES[method],
            label=LABELS[method],
            zorder=ZORDER[method],
        )
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Planning round")
    ymax = float(epochs[metric].max())
    ax.set_ylim(-0.5 if metric != "gpu_count" else 0, max(8.0, ymax * 1.18 if metric != "gpu_count" else ymax + 3))
    decorate_axis(ax, max_round)
    add_legend(ax)
    fig.subplots_adjust(left=0.18, right=0.99, bottom=0.22, top=0.71)
    save_fig(fig, FIGURE_ROOT / output_name, plt)


def plot_preservation(similarity: pd.DataFrame, plt: Any) -> None:
    from matplotlib.ticker import PercentFormatter

    max_round = int(similarity["round"].max())
    fig, ax = plt.subplots(figsize=(SINGLE_COL_WIDTH_IN, 1.78))
    for method in PLOT_ORDER:
        sub = similarity[similarity["method"] == method].sort_values("round")
        ax.plot(
            sub["round"].to_numpy(dtype=float),
            sub["exact_workload_source_preservation"].to_numpy(dtype=float),
            drawstyle="steps-post",
            color=COLORS[method],
            linewidth=1.45,
            linestyle=LINESTYLES[method],
            label=LABELS[method],
            zorder=ZORDER[method],
        )
    ax.set_ylabel("Workload pres.")
    ax.set_xlabel("Planning round")
    ax.set_ylim(0.0, 1.05)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    decorate_axis(ax, max_round)
    add_legend(ax)
    fig.subplots_adjust(left=0.18, right=0.99, bottom=0.22, top=0.71)
    save_fig(fig, FIGURE_ROOT / "progressive_churn_workload_preservation_four_methods", plt)


def plot_unpreserved_placements(similarity: pd.DataFrame, plt: Any) -> None:
    work = similarity.copy()
    work["unpreserved_placements"] = (
        work["source_instances"].astype(float) - work["preserved_placements_mapped"].astype(float)
    ).clip(lower=0.0)
    max_round = int(work["round"].max())
    fig, ax = plt.subplots(figsize=(SINGLE_COL_WIDTH_IN, 1.78))
    for method in PLOT_ORDER:
        sub = work[work["method"] == method].sort_values("round")
        ax.plot(
            sub["round"].to_numpy(dtype=float),
            sub["unpreserved_placements"].to_numpy(dtype=float),
            drawstyle="steps-post",
            color=COLORS[method],
            linewidth=1.45,
            linestyle=LINESTYLES[method],
            label=LABELS[method],
            zorder=ZORDER[method],
        )
    ax.set_ylabel("Changed placements")
    ax.set_xlabel("Planning round")
    ymax = float(work["unpreserved_placements"].max())
    ax.set_ylim(-0.5, max(8.0, ymax * 1.18))
    decorate_axis(ax, max_round)
    add_legend(ax)
    fig.subplots_adjust(left=0.18, right=0.99, bottom=0.22, top=0.71)
    save_fig(fig, FIGURE_ROOT / "progressive_churn_changed_workload_placements_four_methods", plt)


def plot_cumulative_extra(epochs: pd.DataFrame, plt: Any) -> None:
    pivot = epochs.pivot_table(index="round", columns="method", values=["gpu_count", "total_fragment_slices"])
    rounds = pivot.index.to_numpy(dtype=float)

    fig, ax1 = plt.subplots(figsize=(SINGLE_COL_WIDTH_IN, 1.78))
    for method in ["affinity_first_parvagpu", "parvagpu_mig", "jormungandr"]:
        extra_gpu = (pivot[("gpu_count", method)] - pivot[("gpu_count", "ours")]).clip(lower=0).cumsum()
        ax1.plot(
            rounds,
            extra_gpu.to_numpy(dtype=float),
            drawstyle="steps-post",
            color=COLORS[method],
            linewidth=1.45,
            linestyle=LINESTYLES[method],
            label=LABELS[method],
            zorder=ZORDER[method],
        )
    ax1.set_ylabel("Extra GPU-rounds")
    ax1.set_xlabel("Planning round")
    max_extra_gpu = max(
        float((pivot[("gpu_count", method)] - pivot[("gpu_count", "ours")]).clip(lower=0).cumsum().max())
        for method in ["affinity_first_parvagpu", "parvagpu_mig", "jormungandr"]
    )
    ax1.set_ylim(0, max(8.0, max_extra_gpu * 1.18))
    decorate_axis(ax1, int(epochs["round"].max()))
    ax1.legend(
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.33),
        frameon=False,
        handlelength=1.25,
        handletextpad=0.35,
        columnspacing=0.7,
        borderaxespad=0.0,
    )
    fig.subplots_adjust(left=0.18, right=0.99, bottom=0.22, top=0.71)
    save_fig(fig, FIGURE_ROOT / "progressive_churn_cumulative_extra_gpu_four_methods", plt)


def plot_cumulative_extra_fragments(epochs: pd.DataFrame, plt: Any) -> None:
    pivot = epochs.pivot_table(index="round", columns="method", values="total_fragment_slices")
    rounds = pivot.index.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(SINGLE_COL_WIDTH_IN, 1.78))
    max_extra = 0.0
    for method in ["affinity_first_parvagpu", "parvagpu_mig", "jormungandr"]:
        extra = (pivot[method] - pivot["ours"]).clip(lower=0).cumsum()
        max_extra = max(max_extra, float(extra.max()))
        ax.plot(
            rounds,
            extra.to_numpy(dtype=float),
            drawstyle="steps-post",
            color=COLORS[method],
            linewidth=1.45,
            linestyle=LINESTYLES[method],
            label=LABELS[method],
            zorder=ZORDER[method],
        )
    ax.set_ylabel("Extra frag.-slice-rounds")
    ax.set_xlabel("Planning round")
    ax.set_ylim(0, max(8.0, max_extra * 1.18))
    decorate_axis(ax, int(epochs["round"].max()))
    ax.legend(
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.33),
        frameon=False,
        handlelength=1.25,
        handletextpad=0.35,
        columnspacing=0.7,
        borderaxespad=0.0,
    )
    fig.subplots_adjust(left=0.18, right=0.99, bottom=0.22, top=0.71)
    save_fig(fig, FIGURE_ROOT / "progressive_churn_cumulative_extra_fragments_four_methods", plt)


def plot_chained_operation(epochs: pd.DataFrame, similarity: pd.DataFrame, plt: Any) -> None:
    import numpy as np

    work = similarity[similarity["round"].astype(int) > 0].copy()
    work["placement_edits"] = (
        work["source_instances"].astype(float)
        + work["target_instances"].astype(float)
        - 2.0 * work["preserved_placements_mapped"].astype(float)
    ).clip(lower=0.0)
    totals = (
        work.groupby(["trace_seed", "method"], as_index=False)["placement_edits"]
        .sum()
    )
    trajectories = (
        epochs.groupby(["round", "method"])["gpu_count"]
        .agg(["median", "min", "max"])
        .reset_index()
    )

    fig, (ax_top, ax_bottom) = plt.subplots(
        2,
        1,
        figsize=(SINGLE_COL_WIDTH_IN, 3.25),
        gridspec_kw={"height_ratios": [1.15, 0.85], "hspace": 0.48},
    )
    for method in PLOT_ORDER:
        sub = trajectories[trajectories["method"] == method].sort_values("round")
        x = sub["round"].to_numpy(dtype=float)
        median = sub["median"].to_numpy(dtype=float)
        lower = sub["min"].to_numpy(dtype=float)
        upper = sub["max"].to_numpy(dtype=float)
        ax_top.fill_between(x, lower, upper, color=COLORS[method], alpha=0.10, linewidth=0)
        ax_top.plot(
            x,
            median,
            color=COLORS[method],
            linewidth=1.45,
            linestyle=LINESTYLES[method],
            label=LABELS[method],
            zorder=ZORDER[method],
        )
    max_round = int(epochs["round"].max())
    ax_top.set_xlim(0, max_round)
    ax_top.set_xticks(list(range(0, max_round + 1, 2)))
    ax_top.set_xticklabels([f"R{idx+1}" for idx in range(0, max_round + 1, 2)])
    ax_top.set_ylabel("Target GPUs")
    ax_top.set_ylim(0, float(epochs["gpu_count"].max()) + 3)
    ax_top.grid(axis="y", color="#D9DEE8", linewidth=0.55)
    ax_top.set_axisbelow(True)
    ax_top.text(0.01, 0.96, "(a)", transform=ax_top.transAxes, ha="left", va="top", fontweight="bold")

    medians = []
    low_errors = []
    high_errors = []
    for method in BAR_ORDER:
        values = totals[totals["method"] == method]["placement_edits"].to_numpy(dtype=float)
        median = float(np.median(values))
        medians.append(median)
        low_errors.append(median - float(np.min(values)))
        high_errors.append(float(np.max(values)) - median)
    x = np.arange(len(BAR_ORDER), dtype=float)
    ax_bottom.bar(
        x,
        medians,
        width=0.62,
        color=[COLORS[method] for method in BAR_ORDER],
        edgecolor="black",
        linewidth=0.30,
        yerr=np.asarray([low_errors, high_errors]),
        error_kw={"elinewidth": 0.65, "capsize": 2.0, "capthick": 0.65},
    )
    ax_bottom.set_xticks(x)
    ax_bottom.set_xticklabels([LABELS[method] for method in BAR_ORDER])
    ax_bottom.set_ylabel("Placement edits")
    ax_bottom.grid(axis="y", color="#D9DEE8", linewidth=0.55)
    ax_bottom.set_axisbelow(True)
    ax_bottom.text(0.01, 0.96, "(b)", transform=ax_bottom.transAxes, ha="left", va="top", fontweight="bold")

    for ax in (ax_top, ax_bottom):
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    handles, labels = ax_top.get_legend_handles_labels()
    order = [labels.index(LABELS[method]) for method in BAR_ORDER]
    fig.legend(
        [handles[idx] for idx in order],
        [labels[idx] for idx in order],
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.55, 0.995),
        frameon=False,
        handlelength=1.35,
        handletextpad=0.28,
        columnspacing=0.58,
        prop={"size": 6.5},
    )
    fig.subplots_adjust(left=0.18, right=0.99, bottom=0.13, top=0.88)
    save_fig(fig, FIGURE_ROOT / "chained_operation", plt)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot progressive workload churn simulation figures.")
    parser.add_argument("--result-dir", type=Path, default=latest_result_dir())
    args = parser.parse_args()
    plt = setup_matplotlib()
    epochs = pd.read_csv(args.result_dir / "epoch_allocations.csv")
    similarity = pd.read_csv(args.result_dir / "allocation_similarity.csv")
    plot_chained_operation(epochs, similarity, plt)
    print("Wrote eval/figures/chained_operation.pdf")


if __name__ == "__main__":
    main()

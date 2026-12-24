"""Render the paper figure for the E3 executor-scale analysis."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

import plot_sections_4_2_4_3 as paper_style
import half_column
import rerun_paths as rp


ROOT = Path(__file__).resolve().parent
DATA = rp.results("e3", "results/e3_executor_scale_20260929_fixed_executor") / "dag_scale_summary.csv"
OUT = rp.figures("e3", "figures/e1_e2_e3_followup_20260929")

COLORS = {
    "balanced": "#161616",
    "flexible_to_constrained": "#00A5CF",
}
MARKERS = {"balanced": "o", "flexible_to_constrained": "^"}
LABELS = {"balanced": "Balanced", "flexible_to_constrained": "Flex. to constr."}
TICKS = [8, 16, 32, 64, 128, 256]
POSITIONS = {value: index for index, value in enumerate(TICKS)}


def configure_x_axis(ax):
    ax.set_xticks(range(len(TICKS)))
    ax.set_xticklabels([])
    for position, value in enumerate(TICKS):
        ax.text(
            position,
            -0.075,
            str(value),
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=6,
            clip_on=False,
        )
    ax.set_xlim(-0.15, len(TICKS) - 0.85)
    ax.tick_params(which="major", length=2, width=0.5, pad=1)
    ax.tick_params(which="minor", length=1, width=0.35)


def save(fig, stem):
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{suffix}", dpi=300, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


def plot_structure(ax, frame):
    for scenario in COLORS:
        sub = frame[frame.scenario == scenario].sort_values("target_gpu")
        for column, linestyle, linewidth, markersize in (
            ("dag_width", "--", 1.0, 2.6),
            ("critical_path_actions", ":", 1.0, 2.6),
        ):
            ax.plot(
                sub.target_gpu.map(POSITIONS),
                sub[column],
                color=COLORS[scenario],
                marker=MARKERS[scenario],
                linestyle=linestyle,
                linewidth=linewidth,
                markersize=markersize,
                markeredgewidth=0.4,
            )
    ax.set_yscale("log")
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel("Nodes", labelpad=1)


def plot_span(ax, frame):
    for scenario in COLORS:
        sub = frame[frame.scenario == scenario].sort_values("target_gpu")
        ax.plot(
            sub.target_gpu.map(POSITIONS),
            sub.estimated_makespan_seconds,
            color=COLORS[scenario],
            marker=MARKERS[scenario],
            linestyle="-",
            linewidth=1.05,
            markersize=2.8,
            markeredgewidth=0.4,
        )
    ax.set_yscale("log")
    spans = frame.estimated_makespan_seconds
    assert spans.between(10, 600).all(), "spans outside the 10-600 s axis"
    ax.set_ylim(10, 600)
    ax.set_yticks([10, 100])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel("Span (s)", labelpad=1)


def clean_panel(ax):
    configure_x_axis(ax)
    paper_style.clean_axis(ax)
    ax.grid(axis="y", color="#D9DEE8", linewidth=0.5, which="major")
    ax.set_axisbelow(True)


def main():
    frame = pd.read_csv(DATA)
    assert set(frame.scenario) == set(COLORS)
    assert all(frame[frame.scenario == scenario].target_gpu.tolist() == TICKS for scenario in COLORS)

    OUT.mkdir(parents=True, exist_ok=True)
    plt = paper_style.setup_matplotlib()
    plt.rcParams.update(
        {
            "font.size": 6.5,
            "axes.labelsize": 6.5,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 5.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(3.35, 0.98))

    plot_structure(axes[0], frame)
    plot_span(axes[1], frame)
    for ax in axes:
        clean_panel(ax)

    scenario_handles = [
        Line2D(
            [0],
            [0],
            color=COLORS[scenario],
            marker=MARKERS[scenario],
            linestyle="-",
            linewidth=1.05,
            markersize=3,
        )
        for scenario in COLORS
    ]
    metric_handles = [
        Line2D([0], [0], color="#666666", linestyle="--", linewidth=1.0),
        Line2D([0], [0], color="#666666", linestyle=":", linewidth=1.0),
    ]
    fig.legend(
        scenario_handles + metric_handles,
        [LABELS[s] for s in COLORS] + ["DAG width", "DAG depth"],
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.035),
        frameon=False,
        handlelength=1.45,
        handletextpad=0.35,
        columnspacing=0.7,
    )
    fig.subplots_adjust(left=0.145, right=0.995, bottom=0.24, top=0.72, wspace=0.43)
    save(fig, "e3_executor_scale_paper")

    # Independent half-column panels for flexible LaTeX placement.
    fig, ax = plt.subplots(figsize=(1.65, 0.82))
    plot_structure(ax, frame)
    clean_panel(ax)
    fig.subplots_adjust(left=0.29, right=0.98, bottom=0.27, top=0.98)
    save(fig, "e3_dag_structure")

    fig, ax = plt.subplots(figsize=(1.65, 0.82))
    plot_span(ax, frame)
    clean_panel(ax)
    fig.subplots_adjust(left=0.29, right=0.98, bottom=0.27, top=0.98)
    save(fig, "e3_idealized_span")

    # Shared legend for the two independent panels.
    fig = plt.figure(figsize=(3.35, 0.18))
    fig.legend(
        scenario_handles + metric_handles,
        [LABELS[s] for s in COLORS] + ["DAG width", "DAG depth"],
        ncol=4,
        loc="center",
        frameon=False,
        handlelength=1.45,
        handletextpad=0.35,
        columnspacing=0.7,
    )
    save(fig, "e3_executor_scale_legend")
    half_column.legend(scenario_handles + metric_handles, [LABELS[s] for s in COLORS] + ["DAG width", "DAG depth"],
                       half_column.folder("e3") / "e3_executor_scale_legend", ncol=4,
                       handlelength=1.45, handletextpad=0.35, columnspacing=0.7)

    frame.to_csv(OUT / "e3_executor_scale_paper_values.csv", index=False)


if __name__ == "__main__":
    main()

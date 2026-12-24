"""Publication panels from three saved scalability repeats; no solver calls."""
from pathlib import Path
import argparse

import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator, ScalarFormatter

import plot_sections_4_2_4_3 as style
import half_column
import rerun_paths as rp

ROOT = Path(__file__).resolve().parent
COLORS = ("#161616", "#237A24", "#00A5CF")
MARKERS = ("o", "s", "^")
STYLES = ("-", "--", "-.")
PANEL_WIDTH = 1.65
PANEL_HEIGHT = 0.90


def plot(data, output):
    d = pd.read_csv(data / "results.csv")
    assert d.valid.all() and d.stage1_status.eq("OPTIMAL").all() and d.stage2_status.eq("OPTIMAL").all()
    counts = d.groupby("point").repeat.agg(["size", "nunique"])
    assert counts.eq(3).all().all(), "Each point must contain three distinct repeats"
    assert not d.duplicated(["point", "repeat"]).any()
    groups = d.groupby(["dimension", "scenario", "point"], as_index=False)
    avg = groups[["stage1_sec", "stage2_sec", "stage3_sec", "target_gpu", "workloads", "logical_options"]].mean()
    assert groups[["target_gpu", "workloads", "logical_options"]].nunique().iloc[:, 3:].eq(1).all().all()
    output.mkdir(parents=True, exist_ok=True)
    avg.to_csv(output / "three_repeat_means.csv", index=False)
    plt = style.setup_matplotlib()
    plt.rcParams.update({"font.size": 6.5, "axes.labelsize": 6.5, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "pdf.fonttype": 42})
    specs = [("D1", "balanced", "target_gpu", "Target GPUs", [8,16,32,64,128,256]),
             ("D1", "flexible_to_constrained", "target_gpu", "Target GPUs", [8,16,32,64,128,256]),
             ("D2", "balanced", "workloads", "Workloads", [7,14,28,56]),
             ("D3", "balanced", "logical_options", "Serving options", [7,14,27,41,84])]
    for dim, scenario, xcol, xlabel, ticks in specs:
        sub = avg[(avg.dimension == dim) & (avg.scenario == scenario)].sort_values(xcol)
        assert sub[xcol].tolist() == ticks
        fig, ax = plt.subplots(figsize=(PANEL_WIDTH, PANEL_HEIGHT))
        for i, column in enumerate(["stage1_sec", "stage2_sec", "stage3_sec"]):
            assert sub[column].between(.008, 3).all()
            ax.plot(sub[xcol], sub[column], color=COLORS[i], marker=MARKERS[i],
                    linestyle=STYLES[i], linewidth=1, markersize=2.7, markeredgewidth=.45)
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(ticks[0] / 1.11, ticks[-1] * 1.11)
        ax.set_yscale("log")
        ax.set_ylim(.008, 3)
        ax.set_yticks([.01, .1, 1])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("")
        ax.set_ylabel("Planning time (s)" if (dim, scenario) in
                      (("D1", "balanced"), ("D2", "balanced")) else "", labelpad=1)
        style.clean_axis(ax)
        ax.tick_params(which="major", length=2, width=.5, pad=1)
        ax.tick_params(which="minor", length=1, width=.35)
        # Fit decorations, keeping the entire log-axis range inside the canvas.
        fig.subplots_adjust(left=.25, right=.965, bottom=.19, top=.988)
        for _ in range(5):
            fig.canvas.draw()
            b = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
            p = ax.get_position()
            left = p.x0 + .01 / PANEL_WIDTH - b.x0
            bottom = p.y0 + .01 / PANEL_HEIGHT - b.y0
            right = p.x1 + 1 - .01 / PANEL_WIDTH - b.x1
            top = min(.988, p.y1 + 1 - .01 / PANEL_HEIGHT - b.y1)
            ax.set_position([left, bottom, right-left, top-bottom])
        fig.canvas.draw()
        b = ax.get_tightbbox(fig.canvas.get_renderer())
        assert b.x0 >= 0 and b.y0 >= 0 and b.x1 <= fig.bbox.width and b.y1 <= fig.bbox.height
        stem = "section4_7_" + dim + "_" + scenario
        alias = {("D1", "balanced"): "D1",
                 ("D1", "flexible_to_constrained"): "D1_flexible",
                 ("D2", "balanced"): "D2",
                 ("D3", "balanced"): "D3"}[(dim, scenario)]
        for ext in ("pdf", "png"):
            fig.savefig(output / f"{stem}.{ext}", dpi=300)
            fig.savefig(output / f"{alias}.{ext}", dpi=300)
        plt.close(fig)
    fig = plt.figure(figsize=(3.35, .18))
    handles = [Line2D([0], [0], color=COLORS[i], marker=MARKERS[i], linestyle=STYLES[i],
                      linewidth=1, markersize=3) for i in range(3)]
    fig.legend(handles, ["Stage 1", "Stage 2", "Stage 3"], loc="center", ncol=3,
               frameon=False, fontsize=6.5, handlelength=1.8, columnspacing=1.5)
    for ext in ("pdf", "png"):
        fig.savefig(output / f"legend.{ext}", dpi=300)
    plt.close(fig)
    half_column.legend(handles, ["Stage 1", "Stage 2", "Stage 3"],
                       half_column.folder("section4_7_half_column") / "legend", handlelength=1.8, columnspacing=1.5)
    (output / "README.md").write_text(
        "# Section 4.7 panels\n\nFour independent 1.65 x 0.90 inch panels; shared legend.pdf. "
        "Arithmetic mean of all three repeats, no error bars. Both axes logarithmic; x base 2. "
        "Shared y limits: 0.008 to 2 seconds (minimum plotted mean 0.00954 s).\n\n"
        "D3 logical serving options 7, 14, 27, 41, 84 correspond to target GPUs "
        "77, 36, 33, 32, 32. This is not a fixed-GPU comparison.\n\n"
        f"Source: {data / 'results.csv'}\nNo experiments rerun.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=rp.results("4.7", "results/final_offline_20260924/4.7"))
    parser.add_argument("--output", type=Path, default=rp.figures("4.7/half_column", "figures/final_offline_20260924/section4_7_half_column"))
    args = parser.parse_args()
    plot(args.data, args.output)

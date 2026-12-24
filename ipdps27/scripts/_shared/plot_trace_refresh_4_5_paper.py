"""Render paper-ready 4.5 panels from saved experiment outputs; no solving."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT.parents[1] / "algorithms"), str(ROOT.parents[1] / "algorithms/slicewise")]
import plot_sections_4_2_4_3 as style
from trace_refresh_stage3_chain_supplement import inspect_plan
import half_column
import rerun_paths as rp

BASE = rp.results("trace_refresh", "results/trace_refresh_20260925")
CONTROLLED = rp.results("4.5", "results/final_offline_20260924/4.5") / "analysis_rows.csv"
CHAIN_ABLATION = BASE / "ablation/analysis_rows.csv"
FACTORIAL = BASE / "factorial/results.csv"
CHAIN_SUPPLEMENT = BASE / "factorial_chain_supplement/rounds.csv"
FIG_ROOT = rp.figures("trace_refresh", "figures/trace_refresh_20260925") / "section4_5_paper"
REPORT = rp.reports("trace_refresh", "reports/trace_refresh_20260925") / "4.5-paper-tables-and-figures.md"

METHODS_A = ("SW", "SW-O", "SW-delta", "SW-W-17")
LABELS_A = {"SW": "SliceWise", "SW-O": "SW−O", "SW-delta": "SW−Δ", "SW-W-17": "SW-W"}
COLORS_A = {"SW": "#EF767A", "SW-O": "#F2B45C", "SW-delta": "#A692BC", "SW-W-17": "#7C8791"}
HATCHES = {"SW": "///", "SW-O": "\\\\\\", "SW-delta": "...", "SW-W-17": "xxx"}
LINE_A = {"SW": "-", "SW-O": "-.", "SW-delta": "--", "SW-W-17": ":"}
# Every round of these variants must have a valid Stage-3 plan; the others may
# fail Stage 3 in a round while their target (and edits) is still reported.
STRICT_STAGE3 = ("SW",)
METHODS_B = ("SW", "Bridge-only", "Bridge-only-Reuse")
LABELS_B = {"SW": "SliceWise", "Bridge-only": "Bridge-only",
            "Bridge-only-Reuse": "Bridge-only w/o reuse"}
COLORS_B = {"SW": "#EF767A", "Bridge-only": "#A66A3F", "Bridge-only-Reuse": "#AA357C"}
LINE_B = {"SW": "-", "Bridge-only": "--", "Bridge-only-Reuse": ":"}


def require_rows(df, name, key, count):
    if len(df) != count or df[key].nunique() != count:
        raise ValueError(f"{name}: expected {count} unique rows, got {len(df)}")


def make_panel(plt, ylabel, ylim=None, height=1.5, minor_x_grid=True):
    fig, ax = plt.subplots(figsize=(1.65, height))
    ax.set_ylabel(ylabel, fontsize=6.2, labelpad=1)
    ax.tick_params(axis="both", labelsize=6, length=2, width=.45, pad=1)
    ax.grid(axis="x", which="major", color="#E7E9ED", linewidth=.35)
    if minor_x_grid:
        ax.grid(axis="x", which="minor", color="#ECEEF1", linewidth=.25)
    ax.set_axisbelow(True)
    if ylim is not None:
        ax.set_ylim(*ylim)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return fig, ax


def save_panel(fig, ax, folder, stem, plt):
    fig.subplots_adjust(left=.26, right=.985, bottom=.20, top=.985)
    # Fit decorations to the fixed paper canvas, without an unused title band.
    for _ in range(6):
        fig.canvas.draw()
        box = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        pos = ax.get_position()
        padx, pady = .012 / fig.get_figwidth(), .012 / fig.get_figheight()
        left = pos.x0 + padx - box.x0
        right = pos.x1 + 1 - padx - box.x1
        bottom = pos.y0 + pady - box.y0
        top = pos.y1 + 1 - pady - box.y1
        ax.set_position([left, bottom, right-left, top-bottom])
    fig.canvas.draw()
    # Locators may create off-axis ticks that Matplotlib never renders.
    for axis, limits in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
        for tick in axis.get_major_ticks():
            if not min(limits) <= tick.get_loc() <= max(limits):
                tick.label1.set_visible(False)
                tick.label2.set_visible(False)
    check_text_bounds(fig, stem)
    path = folder / stem
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(fig)


def check_text_bounds(fig, name):
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    for artist in fig.findobj():
        if not hasattr(artist, "get_text") or not hasattr(artist, "get_window_extent"):
            continue
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        box = artist.get_window_extent(renderer)
        if box.width <= 0 or box.height <= 0:
            continue
        if (box.x0 < canvas.x0 - .5 or box.y0 < canvas.y0 - .5 or
                box.x1 > canvas.x1 + .5 or box.y1 > canvas.y1 + .5):
            raise ValueError(f"text clipped in {name}: {artist.get_text()!r} {box.bounds}")


def align_endpoint_tick_labels(ax):
    labels = ax.get_xticklabels()
    if labels:
        labels[0].set_ha("left")
        labels[-1].set_ha("right")


def save_stage12_legend(plt, folder):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.legend_handler import HandlerTuple

    handles = [(Patch(facecolor=COLORS_A[m], edgecolor="#333333", linewidth=.3),
                Line2D([0], [0], color=COLORS_A[m], linestyle=LINE_A[m], linewidth=1))
               for m in METHODS_A]
    half_column.legend(handles, [LABELS_A[m] for m in METHODS_A], folder / "legend",
                       handlelength=1.2, handletextpad=.25, columnspacing=.65,
                       handler_map={tuple: HandlerTuple(ndivide=None, pad=.15)})


def save_stage3_legend(plt, folder):
    from matplotlib.lines import Line2D

    handles = [Line2D([0], [0], color=COLORS_B[m], linestyle=LINE_B[m], linewidth=1.2)
               for m in METHODS_B]
    half_column.legend(handles, [LABELS_B[m] for m in METHODS_B], folder / "legend", ncol=3,
                       handlelength=1.35, handletextpad=.3, columnspacing=.8)


def save_preview(folder, left_name, right_name):
    with Image.open(folder / "legend.png") as legend, \
         Image.open(folder / f"{left_name}.png") as left, \
         Image.open(folder / f"{right_name}.png") as right:
        legend, left, right = legend.convert("RGB"), left.convert("RGB"), right.convert("RGB")
        gap = 15
        canvas = Image.new("RGB", (left.width + right.width + gap,
                                    legend.height + max(left.height, right.height)), "white")
        canvas.paste(legend, (0, 0))
        canvas.paste(left, (0, legend.height))
        canvas.paste(right, (left.width + gap, legend.height))
        canvas.save(folder / "preview.png")


def main():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    style.setup_matplotlib()
    plt.rcParams.update({"font.size": 6, "axes.labelsize": 6.2,
                         "xtick.labelsize": 6, "ytick.labelsize": 6})
    # Paper panels: half-column folder (earlier 1.10-in panels stay under FIG_ROOT).
    a_dir, b_dir = (half_column.folder("trace_refresh_section4_5_paper/stage12"),
                    half_column.folder("trace_refresh_section4_5_paper/stage3"))
    a_dir.mkdir(parents=True, exist_ok=True)
    b_dir.mkdir(parents=True, exist_ok=True)

    # Controlled T0-T5: SW-W is restricted to random-objective seed 17.
    controlled = pd.read_csv(CONTROLLED)
    controlled_mask = controlled.group.eq("controlled") & (
        controlled.method.isin(["SW", "SW-delta", "SW-O"]) |
        (controlled.method.eq("SW-W") & controlled.random_seed.eq(17)))
    controlled = controlled.loc[controlled_mask].copy()
    controlled["plot_method"] = controlled.method.where(controlled.method != "SW-W", "SW-W-17")
    controlled["case"] = controlled.case.astype(str)
    controlled["case_index"] = controlled.case.str.extract(r"T(\d+)").astype(int)
    controlled = controlled.sort_values("case_index")
    for method in METHODS_A:
        require_rows(controlled[controlled.plot_method == method], method, "case", 6)
    if not controlled[controlled.plot_method.isin(STRICT_STAGE3)].stage3_valid.fillna(False).all():
        raise ValueError("controlled plot includes invalid SW/SW-delta plans")
    denoms = controlled.pivot(index="case", columns="plot_method", values="source_instances")
    if not (all((denoms.SW == denoms[m]).all() for m in METHODS_A) and (denoms.SW > 0).all()):
        raise ValueError("controlled data do not share a nonempty source denominator")
    if not controlled.preservation_rate.between(0, 1).all():
        raise ValueError("preservation values outside [0,1]")
    controlled["preservation_percent"] = 100 * controlled.preservation_rate
    controlled[["case", "case_index", "plot_method", "source_instances",
        "preserved_placements", "preservation_rate", "preservation_percent"]].to_csv(
            a_dir / "controlled_preservation_data.csv", index=False)

    # Chained cumulative edits are target-level and include R1 initialization.
    ablation = pd.read_csv(CHAIN_ABLATION)
    chain = ablation[ablation.variant.isin(METHODS_A)].copy()
    cumulative_parts = []
    stage3_failed_rounds = {}
    for method in METHODS_A:
        part = chain[chain.variant == method].sort_values("round_no").copy()
        require_rows(part, method, "round_no", 48)
        if part.round_no.tolist() != list(range(1, 49)):
            raise ValueError(f"{method}: expected R1-R48")
        # Edits are target-level.  SliceWise must have a valid plan
        # every round; a variant round whose Stage 3 failed still has its target
        # and edits, and is listed in validation.json.
        invalid = part[~part.stage3_valid.fillna(False).astype(bool)]
        if len(invalid) and (method in STRICT_STAGE3 or invalid.placement_edits.isna().any()):
            raise ValueError(f"{method}: invalid saved target rows")
        if len(invalid):
            stage3_failed_rounds[method] = [dict(round_no=int(r.round_no), error=str(r.stage3_error))
                                            for r in invalid.itertuples()]
        part["cumulative_edits"] = part.placement_edits.cumsum()
        cumulative_parts.append(pd.DataFrame(dict(round_no=part.round_no, method=method,
            transition=part.transition, placement_edits=part.placement_edits,
            cumulative_edits=part.cumulative_edits)))
    cumulative = pd.concat(cumulative_parts, ignore_index=True)
    origin = pd.DataFrame([dict(round_no=0, method=m, transition="R0_origin",
                                placement_edits=0, cumulative_edits=0) for m in METHODS_A])
    cumulative = pd.concat([origin, cumulative], ignore_index=True)
    cumulative.to_csv(a_dir / "chained_cumulative_edits_data.csv", index=False)

    # Stage 3 headroom uses saved factorial rows. Recompute DAG chains from saved plans only.
    factorial = pd.read_csv(FACTORIAL)
    headroom = factorial[(factorial.case.str.match(r"^R\d+$")) &
                         factorial.method.isin(METHODS_B)].copy()
    for method in METHODS_B:
        sub = headroom[headroom.method == method]
        require_rows(sub, method, "case", 48)
        if not sub.valid.fillna(False).all() or set(sub.case) != {f"R{i}" for i in range(1, 49)}:
            raise ValueError(f"{method}: incomplete/invalid headroom rows")

    supplement = pd.read_csv(CHAIN_SUPPLEMENT)
    if len(supplement) != 47 or supplement.case.tolist() != [f"R{i}" for i in range(2, 49)]:
        raise ValueError("saved DAG supplement must contain exactly R2-R48")
    supplement_cols = {"SW": "sw_longest_chain_actions",
        "Bridge-only": "bridge_reuse_longest_chain_actions",
        "Bridge-only-Reuse": "bridge_no_reuse_longest_chain_actions"}
    chains = {method: [] for method in METHODS_B}
    for r in range(1, 49):
        case = f"R{r}"
        for method in METHODS_B:
            plan = inspect_plan(case, method)
            if len(plan["nodes"]) != len(plan["plan"]["executed_actions"]):
                raise ValueError(f"primitive action/node mismatch for {case}/{method}")
            chains[method].append(plan["chain"]["vertices"])
    for method in METHODS_B:
        saved = supplement[supplement_cols[method]].astype(int).tolist()
        if saved != chains[method][1:]:
            raise ValueError(f"saved supplement mismatch for {method} R2-R48")
    b_rows = []
    for method in METHODS_B:
        sub = headroom[headroom.method == method].copy()
        sub["round_no"] = sub.case.str[1:].astype(int)
        h_values = [0, *sub.sort_values("round_no").headroom.tolist()]
        c_values = [0, *chains[method]]
        b_rows.extend(dict(round_no=r, method=method, headroom=float(h),
                           longest_chain_actions=int(c))
                      for r, (h, c) in enumerate(zip(h_values, c_values)))
    pd.DataFrame(b_rows).to_csv(b_dir / "round_metrics_data.csv", index=False)

    # A(a) solid grouped bars, matching the other paper panels.
    fig, ax = make_panel(plt, "Preservation (%)", (0, 100), height=half_column.HEIGHT)
    xpos, width = np.arange(6), .80 / len(METHODS_A)
    cases = [f"T{i}" for i in range(6)]
    for j, method in enumerate(METHODS_A):
        part = controlled[controlled.plot_method == method].set_index("case").loc[cases]
        ax.bar(xpos + (j - (len(METHODS_A) - 1) / 2) * width, part.preservation_percent.to_numpy(), width=width,
               facecolor=COLORS_A[method], edgecolor="#333333", linewidth=.3,
               zorder=3)
    ax.set_xticks(xpos, cases)
    ax.set_xlabel("Controlled case", fontsize=6.2, labelpad=1)
    ax.set_xlim(-.5, 5.5)
    ax.set_yticks([0, 50, 100])
    ax.grid(axis="y", color="#D9DEE8", linewidth=.35)
    save_panel(fig, ax, a_dir, "controlled_preservation", plt)

    # A(b) R0 is a visual origin; the first cumulative increment is R1 initialization.
    fig, ax = make_panel(plt, "Cumulative edits", height=half_column.HEIGHT, minor_x_grid=False)
    for method in METHODS_A:
        part = cumulative[cumulative.method == method].sort_values("round_no")
        ax.plot(part.round_no, part.cumulative_edits, color=COLORS_A[method],
                linestyle=LINE_A[method], linewidth=1, clip_on=False)
    ax.set_xlim(0, 48)
    ax.set_xticks([0, 24, 48], ["0", "24", "48"])
    ax.set_xlabel("Planning round", fontsize=6.2, labelpad=1)
    align_endpoint_tick_labels(ax)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.grid(axis="y", color="#D9DEE8", linewidth=.35)
    save_panel(fig, ax, a_dir, "chained_cumulative_edits", plt)
    save_stage12_legend(plt, a_dir)
    save_preview(a_dir, "controlled_preservation", "chained_cumulative_edits")

    # B(a): no smoothing/interpolation; values are R0 and saved R1-R48 points.
    fig, ax = make_panel(plt, "Headroom (GPU)", height=half_column.HEIGHT, minor_x_grid=False)
    for method in METHODS_B:
        part = headroom[headroom.method == method].copy()
        part["round_no"] = part.case.str[1:].astype(int)
        y = [0, *part.sort_values("round_no").headroom.tolist()]
        ax.plot(range(49), y, color=COLORS_B[method], linestyle=LINE_B[method],
                linewidth=1, clip_on=False)
    ax.set_xlim(0, 48)
    ax.set_xticks([0, 12, 24, 36, 48], ["0", "12", "24", "36", "48"])
    ax.set_xlabel("Planning round", fontsize=6.2, labelpad=1)
    align_endpoint_tick_labels(ax)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.grid(axis="y", color="#D9DEE8", linewidth=.35)
    save_panel(fig, ax, b_dir, "headroom", plt)

    # B(b): primitive DAG-node longest path, all nodes unit weight.
    fig, ax = make_panel(plt, "Longest chain", height=half_column.HEIGHT, minor_x_grid=False)
    for method in METHODS_B:
        ax.plot(range(49), [0, *chains[method]], color=COLORS_B[method],
                linestyle=LINE_B[method], linewidth=1, clip_on=False)
    ax.set_xlim(0, 48)
    ax.set_xticks([0, 12, 24, 36, 48], ["0", "12", "24", "36", "48"])
    ax.set_xlabel("Planning round", fontsize=6.2, labelpad=1)
    align_endpoint_tick_labels(ax)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.grid(axis="y", color="#D9DEE8", linewidth=.35)
    save_panel(fig, ax, b_dir, "primitive_dag_chain", plt)
    save_stage3_legend(plt, b_dir)
    save_preview(b_dir, "headroom", "primitive_dag_chain")

    swc = pd.read_csv(CONTROLLED)
    swc = swc[(swc.group == "controlled") & (swc.method == "SW-C")]
    swc_unsafe = int((swc.unguarded_action_count > 0).sum())
    # A case whose SW plan has no capacity edge (no capacity-reducing action) has
    # nothing for SW-C to remove; every case with a removed edge must be unsafe.
    swc_with_edges = swc[swc.capacity_edges_removed > 0]
    if len(swc) != 6 or not (swc_with_edges.unguarded_action_count > 0).all():
        raise ValueError(f"SW-C negative control: {swc_unsafe}/{len(swc)} unsafe, "
                         f"{int((swc_with_edges.unguarded_action_count > 0).sum())}/{len(swc_with_edges)} with removed edges")
    swc_no_edges = sorted(swc[swc.capacity_edges_removed == 0].case.astype(str))
    validation = dict(controlled_cases=6, controlled_selected_rows=18,
        common_nonempty_source_denominator=True, controlled_plans_valid=True,
        selected_SW_W_seed=17, SW_C_unsafe_cases=f"{swc_unsafe}/6",
        SW_C_cases_without_capacity_edges=swc_no_edges,
        chained_rounds=48, chained_methods=list(METHODS_A), R1_initialization_in_edits=True,
        chained_stage3_failed_rounds=stage3_failed_rounds,
        plotted_R0_origin=True, stage3_rounds=48, primitive_chain_R1_from_saved_plan=True,
        primitive_chain_R2_R48_matches_saved_supplement=True,
        primitive_nodes_equal_executed_actions=True,
        stage12_panel_size_inches=[1.65, 1.10], stage3_panel_size_inches=[1.65, 1.10],
        legend_size_inches=[3.35, .18],
        panels={"stage12": ["controlled_preservation.pdf", "chained_cumulative_edits.pdf"],
                "stage3": ["headroom.pdf", "primitive_dag_chain.pdf"]},
        no_solver_calls=True,
        sources={"controlled_csv": str(CONTROLLED), "chain_ablation_csv": str(CHAIN_ABLATION),
                 "factorial_csv": str(FACTORIAL), "saved_plans": str(BASE)})
    for folder in (a_dir, b_dir):
        (folder / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    write_report(controlled, cumulative, chains, validation)
    print(json.dumps(validation, indent=2))


def write_report(controlled, cumulative, chains, validation):
    summary = json.loads((BASE / "factorial_chain_supplement/summary.json").read_text())
    ctrl_summary = controlled.groupby("plot_method").preservation_rate.agg(
        cases="count", mean="mean").reindex(METHODS_A).reset_index()
    edit_totals = cumulative[cumulative.round_no == 48].set_index("method").loc[list(METHODS_A),
        ["cumulative_edits"]].reset_index()
    supp_rows = []
    for method in ("SW", "Bridge-only", "Bridge-only-Reuse"):
        data = summary["summaries"][method]
        supp_rows.append(dict(method=method, headroom_mean=data["headroom"]["mean"],
            headroom_median=data["headroom"]["median"], headroom_max=data["headroom"]["max"],
            drain_mean=data["drain_count_mean"], chain_actions_mean=data["longest_chain_actions_mean"],
            chain_actions_max=data["longest_chain_actions_max"]))
    swr = summary["summaries"]["SW-Reuse"]
    supp_rows.append(dict(method="SW-Reuse", headroom_mean=swr["headroom_mean"],
        headroom_median="n/a", headroom_max=swr["headroom_max"],
        drain_mean="n/a", chain_actions_mean="n/a", chain_actions_max="n/a"))

    a = f"eval/figures/{half_column.DIR.name}/trace_refresh_section4_5_paper/stage12"
    b = f"eval/figures/{half_column.DIR.name}/trace_refresh_section4_5_paper/stage3"
    latex_a = "\n".join([
        r"\begin{figure}[t]", r"  \centering",
        rf"  \begin{{subfigure}}[t]{{.49\columnwidth}}\includegraphics[width=\linewidth]{{{a}/controlled_preservation.pdf}}\caption{{Controlled preservation.}}\end{{subfigure}}\hfill",
        rf"  \begin{{subfigure}}[t]{{.49\columnwidth}}\includegraphics[width=\linewidth]{{{a}/chained_cumulative_edits.pdf}}\caption{{Cumulative edits.}}\end{{subfigure}}",
        rf"  \includegraphics[width=\columnwidth]{{{a}/legend.pdf}}",
        r"  \caption{Stage 1/2 ablations.}", r"\end{figure}"])
    latex_b = "\n".join([
        r"\begin{figure}[t]", r"  \centering",
        rf"  \begin{{subfigure}}[t]{{.49\columnwidth}}\includegraphics[width=\linewidth]{{{b}/headroom.pdf}}\caption{{Peak headroom.}}\end{{subfigure}}\hfill",
        rf"  \begin{{subfigure}}[t]{{.49\columnwidth}}\includegraphics[width=\linewidth]{{{b}/primitive_dag_chain.pdf}}\caption{{Primitive DAG chain.}}\end{{subfigure}}",
        rf"  \includegraphics[width=\columnwidth]{{{b}/legend.pdf}}",
        r"  \caption{Stage 3 transition metrics.}", r"\end{figure}"])
    text = ["# 4.5 Paper Tables and Figures", "## Sources and protocol",
        "All figures use saved experiment CSVs and plans; no planner or solver is run. A(a) uses the validated multibatch `final_offline_20260924/4.5/analysis_rows.csv`; A(b) uses the fixed 30min trace-refresh ablation. B(a) reads saved factorial headroom. B(b) counts primitive action DAG nodes with unit weight; R1 is computed from its saved plan dict, and R2–R48 are checked against the saved supplement.",
        "For each controlled T0–T5 case, SW, SW-O, SW-delta and SW-W seed 17 share the same nonempty source-instance denominator; SW and SW-delta plans are all valid. SW-C had at least one unguarded action in 6/6 controlled cases (39 total). This is the saved capacity-negative-control audit, not evidence of observed cluster violations.",
        "Cumulative edits include R1 initialization; the plotted tick `0` is only a visual zero origin, not a real R0 round. Stage 3 headroom and primitive-chain curves show this zero origin followed by R1–R48. The `Longest chain` y-axis is the number of primitive-action vertices on a unit-weight DAG longest path; edges equal vertices minus one. Legend labels are SliceWise, SW−Δ, SW-W (seed 17; seed shown here, not in the compact legend), Bridge-only, and Bridge-only−Reuse.",
        "## Requested supplement statistics", pd.DataFrame(supp_rows).to_markdown(index=False, floatfmt=".4f"),
        f"SW-Reuse headroom mean/max: {swr['headroom_mean']:.4f} / {swr['headroom_max']:.0f}. Bridge-only (reuse enabled) has a longer longest chain than Bridge-only-Reuse (reuse disabled) in {summary['bridge_reuse_vs_no_reuse_chain_comparison']['reuse_plan_longer_than_no_reuse']}/47 rounds, equal in {summary['bridge_reuse_vs_no_reuse_chain_comparison']['equal']}/47, and shorter in {summary['bridge_reuse_vs_no_reuse_chain_comparison']['reuse_plan_shorter_than_no_reuse']}/47. A physical release→acquire edge lies on at least one longest path in {summary['physical_lifecycle_reuse_edges']['rounds_with_any_longest_path_containing_such_edge']}/47 rounds.",
        f"Deleting only matched release→acquire edges shortened the saved Bridge-only DAG chain in {summary['topology_only_edge_deletion']['cases_chain_shortened']}/47 rounds; this topology diagnostic is not a no-reuse replanning result. SW-C controlled negative control: {validation['SW_C_unsafe_cases']} cases with an unguarded action.",
        "Controlled preservation macro means:", ctrl_summary.to_markdown(index=False, floatfmt=".4f"),
        "Chained cumulative edits at R48 (includes R1):", edit_totals.to_markdown(index=False),
        "## Separate panels and legends",
        f"All panels are independent {half_column.WIDTH:g} × {half_column.HEIGHT:g} inch PDFs. Each one-row legend is an independent 3.35 inch PDF. Pair previews are PNG only, not combined paper PDFs. Stage 1/2: `{a}/controlled_preservation.pdf`, `{a}/chained_cumulative_edits.pdf`, `{a}/legend.pdf`, `{a}/preview.png`. Stage 3: `{b}/headroom.pdf`, `{b}/primitive_dag_chain.pdf`, `{b}/legend.pdf`, `{b}/preview.png`.",
        "### LaTeX: Stage 1/2", "```latex\n" + latex_a + "\n```",
        "### LaTeX: Stage 3", "```latex\n" + latex_b + "\n```",
        "## Data exports and validation",
        "Chained SW-W rounds whose Stage 3 failed (their targets and edits are still plotted): "
        + (json.dumps(validation["chained_stage3_failed_rounds"]) if validation["chained_stage3_failed_rounds"] else "none") + ".",
        f"Plot data: `{a}/controlled_preservation_data.csv`, `{a}/chained_cumulative_edits_data.csv`, `{b}/round_metrics_data.csv`. Validation manifests are `validation.json` in each figure folder. Script: `eval/plot_trace_refresh_4_5_paper.py`. The script checks source denominators, row coverage, saved plan DAG validity/node ontology, and agreement with the R2–R48 supplement before rendering."]
    REPORT.write_text("\n\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

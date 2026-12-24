"""Fig. 15/16 from the final E1 SliceWise run (2026-09-30), in the original Fig. 15/16 style."""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/slicewise-mpl")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import half_column


ROOT = Path(__file__).resolve().parent
RUN = (
    ROOT.parent
    / "k8s-extension-go/experiments/three-gpu-live-20260926/cluster_results/"
    "20260930T154846.076040Z"  # final E1 SliceWise run (E1_FINAL_20260930.md)
)
OUT = ROOT / "figures/e1_final_20260930"
PINK = "#EF767A"
GRAY = "#A7A9AC"
ROUND_PANEL_SIZE = (3.35, 1.15)
# Paper versions of Fig. 15/16 with less height, in the new figure folder (2026-10-01).
PAPER = half_column.folder("e1_execution")
FIG15_SIZE = (3.35, 0.85)
FIG16_SIZE = (3.35, 1.20)


def style(ax, axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=axis, color="#D9DEE8", linewidth=0.45)
    ax.set_axisbelow(True)
    ax.tick_params(pad=2, length=2.5, width=0.6)


def save(fig, name, folder=OUT):
    fig.tight_layout(pad=0.2)
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


def load_actions():
    rounds = {}
    records = []
    for round_id in range(1, 13):
        plan = json.loads((RUN / "plans" / f"r{round_id:02d}_terminal_plan.json").read_text())
        status = {item["id"]: item for item in plan["status"]["actionStatuses"]}
        nodes = {item["id"]: item for item in plan["spec"]["actionDag"]["nodes"]}
        rounds[round_id] = (status, nodes)
        records.extend(status.values())
    return rounds, records


def workload_family(workload: str) -> str:
    if workload.startswith("gpt2"):
        return "GPT-2"
    if workload.startswith("llama"):
        return "Llama"
    return "vision"


def dependency_of_type(action_id, wanted, status, nodes):
    for dependency in nodes.get(action_id, {}).get("dependsOn", []):
        if dependency in status and status[dependency]["type"] == wanted:
            return dependency
    raise AssertionError(f"{action_id} lacks {wanted} dependency")


def action_plot_values(rounds, records):
    values = defaultdict(list)
    for action in records:
        action_type = action["type"]
        duration = float(action.get("durationSeconds") or 0.0)
        if action_type in {"configure_full_template", "configure_partial_profile"}:
            values["Configure MIG"].append(duration)
        elif action_type == "register_mig_devices":
            values["Register MIG devices"].append(duration)
        elif action_type == "delete_instance":
            values["Delete instance"].append(duration)
        elif action_type == "clear_template":
            values["Clear MIG"].append(duration)

    for status, nodes in rounds.values():
        for action_id, action in status.items():
            if action["type"] != "activate_instance_route":
                continue
            dependency_types = {
                status[dependency]["type"]
                for dependency in nodes.get(action_id, {}).get("dependsOn", [])
                if dependency in status
            }
            if "verify_batch" in dependency_types:
                verify = dependency_of_type(action_id, "verify_batch", status, nodes)
                apply = dependency_of_type(verify, "apply_batch", status, nodes)
                patch = dependency_of_type(apply, "patch_batch_config", status, nodes)
                total = sum(
                    float(status[item].get("durationSeconds") or 0.0)
                    for item in (patch, apply, verify, action_id)
                )
                values["Batch update"].append(total)
            else:
                family = workload_family(action.get("model") or "")
                values[f"Activate new ({family})"].append(
                    float(action.get("durationSeconds") or 0.0)
                )

    order = [
        "Configure MIG",
        "Register MIG devices",
        "Activate new (vision)",
        "Activate new (GPT-2)",
        "Activate new (Llama)",
        "Batch update",
        "Delete instance",
        "Clear MIG",
    ]
    rows = [
        {
            "action": action,
            "samples": len(values[action]),
            "median_seconds": float(np.median(values[action])),
        }
        for action in order
    ]
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7,
            "axes.labelsize": 7,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    makespan = pd.read_csv(RUN / "analysis/s46_makespan.csv")
    rounds, records = load_actions()
    action_values = action_plot_values(rounds, records)
    action_values.to_csv(OUT / "fig16_action_duration_values.csv", index=False)
    round_labels = [rf"$R^{{\prime}}_{{{i}}}$" for i in range(1, 13)]

    # Fig. 15: preserve the original single-series composition.
    fig, ax = plt.subplots(figsize=FIG15_SIZE)
    ax.bar(
        makespan.live_round,
        makespan.measured_makespan_s,
        width=0.65,
        color=PINK,
        edgecolor="black",
        linewidth=0.4,
    )
    ax.set_xticks(range(1, 13), round_labels, fontsize=6)
    ax.set_ylabel("Execution\ntime (s)", labelpad=2, linespacing=0.95)
    ax.set_ylim(0, 45)
    ax.set_yticks([0, 20, 40])
    ax.set_xlim(0.4, 12.6)
    style(ax)
    save(fig, "fig15_transition_makespan", PAPER)

    # Additional diagnostic figure, kept separate from Fig. 15.
    fig, ax = plt.subplots(figsize=(3.35, 1.3))
    x = makespan.live_round.to_numpy()
    width = 0.36
    ax.bar(
        x - width / 2,
        makespan.measured_makespan_s,
        width=width,
        color=PINK,
        edgecolor="black",
        linewidth=0.35,
        label="Measured",
    )
    ax.bar(
        x + width / 2,
        makespan.critical_path_estimate_s,
        width=width,
        color=GRAY,
        edgecolor="black",
        linewidth=0.35,
        label="CP estimate",
    )
    ax.set_xticks(range(1, 13), round_labels, fontsize=6)
    ax.set_ylabel("Execution time (s)", labelpad=2)
    ax.set_ylim(0, 45)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_xlim(0.4, 12.6)
    ax.legend(
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
        borderaxespad=0.15,
        handlelength=1.2,
    )
    style(ax)
    save(fig, "fig15_makespan_vs_critical_path")

    # Fig. 16: merged configuration and batch actions; no place_instance bar.
    fig, ax = plt.subplots(figsize=FIG16_SIZE)
    y = np.arange(len(action_values))
    ax.barh(
        y,
        action_values.median_seconds,
        height=0.65,
        color=PINK,
        edgecolor="black",
        linewidth=0.4,
    )
    ax.set_yticks(y, action_values.action)
    ax.invert_yaxis()
    ax.set_xlabel("Median action duration (s)", labelpad=2)
    ax.set_xlim(0, action_values.median_seconds.max() * 1.22)
    for index, value in enumerate(action_values.median_seconds):
        ax.text(value + 0.08, index, f"{value:.3f}", va="center", fontsize=6)
    style(ax, "x")
    save(fig, "fig16_action_durations", PAPER)


if __name__ == "__main__":
    main()

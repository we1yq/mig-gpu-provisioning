from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
RESULT_ROOT = ROOT / "results/real3gpu_section432"
FIGURE_ROOT = ROOT / "figures/real3gpu_section432"
RUN_DIRS = [
    ROOT / "3gpu_test/results/real_3gpu_k8s/real3gpu-section44-run2",
    ROOT / "3gpu_test/results/real_3gpu_k8s/real3gpu-section44-run3",
]
RUN_LABELS = ["r2", "r3"]
FIGURE_PAD_IN = 0.01
FIGURE_DPI = 300
TARGET_YTICK_SPACING_IN = 4.0 / 25.4

METHOD_COLORS = {
    "SliceWise": "#EF767A",
}
ACTION_COLORS = {
    "Create pod": "#66BC98",
    "Delete pod": "#AAD09D",
    "Create MIG": "#E3EA96",
    "Delete MIG": "#FCDCB9",
}


def apply_style() -> None:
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
            "legend.fontsize": 7.8,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def match_y_tick_spacing(fig: Any, ax: Any, target_in: float = TARGET_YTICK_SPACING_IN) -> None:
    ticks = [tick for tick in ax.get_yticks() if ax.get_ylim()[0] <= tick <= ax.get_ylim()[1]]
    if len(ticks) < 2:
        return
    fig.canvas.draw()
    points = ax.transData.transform([(0, tick) for tick in ticks])
    distances = [
        abs(points[idx + 1][1] - points[idx][1]) / fig.dpi
        for idx in range(len(points) - 1)
    ]
    current = sum(distances) / len(distances)
    if current <= 0:
        return
    width, height = fig.get_size_inches()
    fig.set_size_inches(width, height * target_in / current, forward=True)


def save_fig(fig: Any, path: Path, *, match_spacing: bool = True) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    if fig.axes and match_spacing:
        match_y_tick_spacing(fig, fig.axes[0])
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=FIGURE_PAD_IN)
    plt.close(fig)


def load_metrics() -> tuple[pd.DataFrame, pd.DataFrame]:
    transition_frames = []
    action_frames = []
    for run, run_dir in zip(RUN_LABELS, RUN_DIRS, strict=True):
        transitions = pd.read_csv(run_dir / "transition_metrics.csv")
        transitions["run"] = run
        transition_frames.append(transitions)
        actions = pd.read_csv(run_dir / "action_statuses.csv")
        actions["run"] = run
        action_frames.append(actions)
    return pd.concat(transition_frames, ignore_index=True), pd.concat(action_frames, ignore_index=True)


def build_round_summary(transitions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for epoch, group in transitions.groupby("epoch", sort=True):
        rows.append(
            {
                "round": int(epoch),
                "transition_makespan_sec": float(group["transitionMakespanSec"].max()),
                "create_pod": int(group["podCreateCount"].max()),
                "delete_pod": int(group["podDeleteCount"].max()),
                "create_mig": int(group["migPartitionCreateCount"].max()),
                "delete_mig": int(group["migPartitionDeleteCount"].max()),
                "source_gpu": int(group["sourceGpuCount"].max()),
                "target_gpu": int(group["targetGpuCount"].max()),
                "final_validation_ok": bool(group["finalValidationOk"].fillna(True).astype(bool).all()),
            }
        )
    return pd.DataFrame(rows)


def plot_makespan(rounds: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.35, 1.72))
    x = np.arange(len(rounds))
    ax.bar(
        x,
        rounds["transition_makespan_sec"].to_numpy(dtype=float),
        width=0.46,
        color=METHOD_COLORS["SliceWise"],
        edgecolor="black",
        linewidth=0.45,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([f"R{value}" for value in rounds["round"]])
    ax.set_ylabel("Transition\nmakespan (s)", labelpad=2)
    ax.set_ylim(0, 30)
    ax.set_yticks([0, 10, 20, 30])
    ax.grid(axis="y", color="#D9DEE8", linewidth=0.55)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout(rect=(0, 0.095, 1, 0.875), pad=0.25)
    match_y_tick_spacing(fig, ax, target_in=4.3 / 25.4)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches=None)
    plt.close(fig)


def plot_operations(rounds: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    components = [
        ("create_pod", "Create pod"),
        ("delete_pod", "Delete pod"),
        ("create_mig", "Create MIG"),
        ("delete_mig", "Delete MIG"),
    ]
    fig, ax = plt.subplots(figsize=(3.35, 1.75))
    x = np.arange(len(rounds))
    bottom = np.zeros(len(rounds), dtype=float)
    for column, label in components:
        values = rounds[column].to_numpy(dtype=float)
        ax.bar(
            x,
            values,
            width=0.48,
            bottom=bottom,
            color=ACTION_COLORS[label],
            edgecolor="black",
            linewidth=0.45,
        )
        bottom += values
    ax.set_xticks(x)
    ax.set_xticklabels([f"R{value}" for value in rounds["round"]])
    ax.set_ylabel("Transition\noperations", labelpad=2)
    ax.set_ylim(0, 10)
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.grid(axis="y", color="#D9DEE8", linewidth=0.55)
    ax.set_axisbelow(True)
    handles = [
        Patch(facecolor=ACTION_COLORS[label], edgecolor="black", linewidth=0.45, label=label)
        for _, label in components
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(0.19, 0.985),
        borderaxespad=0.0,
        handlelength=1.15,
        handletextpad=0.35,
        columnspacing=0.85,
        labelspacing=0.18,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.78), pad=0.25)
    save_fig(fig, path)


def plot_action_runtime(actions: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    keep = {
        "configure_full_template": "Configure MIG",
        "register_mig_devices": "Register devices",
        "place_instance": "Create pod",
        "activate_instance_route": "Activate route",
        "delete_instance": "Delete pod",
        "clear_template": "Clear MIG",
    }
    other = {
        "allocate_gpu",
        "bind_target_gpu",
        "clear_gpu_binding",
        "deactivate_instance_route",
        "return_gpu",
    }
    filtered = actions[actions["type"] != "wait_instance_drain"].copy()
    rows = []
    for action_type, label in keep.items():
        values = filtered[filtered["type"] == action_type]["durationSeconds"].to_numpy(dtype=float)
        if len(values):
            rows.append({"label": label, "max_sec": float(np.max(values))})
    other_values = filtered[filtered["type"].isin(other)]["durationSeconds"].to_numpy(dtype=float)
    if len(other_values):
        rows.append({"label": "Other", "max_sec": float(np.max(other_values))})
    plot_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(3.55, 1.75))
    x = np.arange(len(plot_df))
    ax.bar(
        x,
        plot_df["max_sec"].to_numpy(dtype=float),
        width=0.46,
        color="#EF767A",
        edgecolor="black",
        linewidth=0.45,
        alpha=0.82,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["label"], rotation=28, ha="right")
    ax.set_ylim(0, 12)
    ax.set_yticks([0, 3, 6, 9, 12])
    ax.set_ylabel("Runtime (s)", labelpad=2)
    ax.grid(axis="y", color="#D9DEE8", linewidth=0.55, which="major")
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout(pad=0.25)
    save_fig(fig, path)


def main() -> None:
    apply_style()
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    transitions, actions = load_metrics()
    rounds = build_round_summary(transitions)
    rounds.to_csv(RESULT_ROOT / "round_summary.csv", index=False)
    action_runtime = actions[
        ["run", "epoch", "type", "category", "durationSeconds", "status"]
    ].copy()
    action_runtime.to_csv(RESULT_ROOT / "executor_action_runtime.csv", index=False)
    plot_makespan(rounds, FIGURE_ROOT / "real3gpu_transition_makespan")
    plot_operations(rounds, FIGURE_ROOT / "real3gpu_transition_operations")
    plot_action_runtime(actions, FIGURE_ROOT / "real3gpu_executor_action_runtime")
    print(f"REAL3GPU_RESULT_DIR={RESULT_ROOT}")
    print(f"REAL3GPU_FIGURE_DIR={FIGURE_ROOT}")


if __name__ == "__main__":
    main()

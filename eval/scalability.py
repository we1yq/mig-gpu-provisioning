from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
RESULT_ROOT = ROOT / "results/scalability"
FIGURE_ROOT = ROOT / "figures"
FIGURE_PAD_IN = 0.01
FIGURE_DPI = 300

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "algorithm"))
sys.path.insert(0, str(ROOT / "algorithm/ours/planner_engine"))

import plan_quality_controlled as pq  # noqa: E402
from migrant_core import physical_ids  # noqa: E402
from migrant_core.transition_planner import effect_aware_dag  # noqa: E402
from migrant_core.transition_planner.internal import action_builder, action_simulator, state_diff  # noqa: E402


SCENARIOS = [
    "T0",  # balanced scale-up
    "T5",  # flexible-to-constrained mix shift
    "T7",  # language request-shape shift
]
DESIRED_GPU_COUNTS = [8, 16, 32, 64, 128, 256]
REPEATS = 3

STAGE_COLORS = {
    "stage1": "#48C0AA",
    "stage2": "#E9C46A",
    "stage3": "#456990",
}
SCENARIO_COLORS = {
    "T0": "#EF767A",
    "T5": "#456990",
    "T7": "#48C0AA",
}


def extend_mock_physical_id_pool(size: int = 2000) -> None:
    pool = tuple(f"P{i:04d}" for i in range(size))
    physical_ids.PHYSICAL_ID_POOL = pool
    state_diff.PHYSICAL_ID_POOL = pool
    action_builder.PHYSICAL_ID_POOL = pool
    action_simulator.PHYSICAL_ID_POOL = pool
    effect_aware_dag.PHYSICAL_ID_POOL = pool


def transition_map() -> dict[str, tuple[str, str, str]]:
    return {sid: (change, src, tgt) for sid, change, src, tgt in pq.TRANSITIONS}


def scaled_demand(name: str, scale: float) -> dict[str, float]:
    base = pq.demand_for(name)
    return {workload: float(value) * float(scale) for workload, value in base.items()}


def run_scaled_transition(
    *,
    scenario_id: str,
    change: str,
    source_name: str,
    target_name: str,
    desired_gpu_count: int,
    scale: float,
    repeat: int,
    feasible_df: pd.DataFrame,
) -> dict[str, Any]:
    source_demand = scaled_demand(source_name, scale)
    target_demand = scaled_demand(target_name, scale)

    current = pq.run_ours_target(
        scenario_id=f"scalability_{scenario_id}_G{desired_gpu_count}_r{repeat}_source",
        demand=source_demand,
        feasible_df=feasible_df,
        prev_state=None,
    )
    target = pq.run_ours_target(
        scenario_id=f"scalability_{scenario_id}_G{desired_gpu_count}_r{repeat}_target",
        demand=target_demand,
        feasible_df=feasible_df,
        prev_state=current.state,
    )
    stage3_start = time.perf_counter()
    transition = effect_aware_dag.run(
        source_state=current.state,
        target_state=target.state,
        src_arrival=source_demand,
        tgt_arrival=target_demand,
        workload_names=pq.WORKLOADS,
        stage_name=f"scalability_{scenario_id}_G{desired_gpu_count}_r{repeat}_stage3",
        transition_demand_policy="min",
    )
    stage3_sec = time.perf_counter() - stage3_start
    action_count = len(transition.get("executed_actions") or [])
    total_sec = float(target.stage1_sec + target.stage2_sec + stage3_sec)

    return {
        "scenario_id": scenario_id,
        "change": change,
        "desired_gpu_count": int(desired_gpu_count),
        "repeat": int(repeat),
        "demand_scale": float(scale),
        "source_gpu_count": int(current.result.gpu_count),
        "target_gpu_count": int(target.result.gpu_count),
        "cluster_gpu_count": int(max(current.result.gpu_count, target.result.gpu_count)),
        "target_instances": int(sum(len(gpu.instances) for gpu in target.result.gpus)),
        "stage1_sec": float(target.stage1_sec),
        "stage2_sec": float(target.stage2_sec),
        "stage3_sec": float(stage3_sec),
        "total_sec": total_sec,
        "stage3_action_count": int(action_count),
    }


def estimate_base_scale(
    *,
    scenario_id: str,
    change: str,
    source_name: str,
    target_name: str,
    feasible_df: pd.DataFrame,
) -> float:
    row = run_scaled_transition(
        scenario_id=scenario_id,
        change=change,
        source_name=source_name,
        target_name=target_name,
        desired_gpu_count=0,
        scale=1.0,
        repeat=0,
        feasible_df=feasible_df,
    )
    base_cluster_gpus = max(1, int(row["cluster_gpu_count"]))
    return float(base_cluster_gpus)


def main() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    failure_path = RESULT_ROOT / "runtime_failures.csv"
    if failure_path.exists():
        failure_path.unlink()
    extend_mock_physical_id_pool()

    feasible_df = pq.build_feasible_option_df()
    transitions = transition_map()

    base_gpu_counts: dict[str, float] = {}
    for scenario_id in SCENARIOS:
        change, source_name, target_name = transitions[scenario_id]
        base_gpu_counts[scenario_id] = estimate_base_scale(
            scenario_id=scenario_id,
            change=change,
            source_name=source_name,
            target_name=target_name,
            feasible_df=feasible_df,
        )
        print(f"{scenario_id}: base cluster GPUs={base_gpu_counts[scenario_id]:.0f}", flush=True)

    sample_rows: list[dict[str, Any]] = []
    for scenario_id in SCENARIOS:
        change, source_name, target_name = transitions[scenario_id]
        base_gpus = base_gpu_counts[scenario_id]
        scenario_hit_license_limit = False
        for desired_gpu_count in DESIRED_GPU_COUNTS:
            if scenario_hit_license_limit:
                print(
                    f"{scenario_id} G{desired_gpu_count}: skipped after prior Gurobi size-limit failure",
                    flush=True,
                )
                continue
            scale = float(desired_gpu_count) / float(base_gpus)
            for repeat in range(REPEATS):
                try:
                    row = run_scaled_transition(
                        scenario_id=scenario_id,
                        change=change,
                        source_name=source_name,
                        target_name=target_name,
                        desired_gpu_count=desired_gpu_count,
                        scale=scale,
                        repeat=repeat,
                        feasible_df=feasible_df,
                    )
                except Exception as exc:  # noqa: BLE001
                    failure_row = {
                        "scenario_id": scenario_id,
                        "change": change,
                        "desired_gpu_count": int(desired_gpu_count),
                        "repeat": int(repeat),
                        "demand_scale": float(scale),
                        "error": str(exc),
                    }
                    pd.DataFrame([failure_row]).to_csv(
                        RESULT_ROOT / "runtime_failures.csv",
                        mode="a",
                        header=not (RESULT_ROOT / "runtime_failures.csv").exists(),
                        index=False,
                    )
                    print(f"{scenario_id} G{desired_gpu_count} r{repeat}: FAILED: {exc}", flush=True)
                    if "Model too large for size-limited license" in str(exc):
                        scenario_hit_license_limit = True
                    break
                sample_rows.append(row)
                print(
                    f"{scenario_id} G{desired_gpu_count} r{repeat}: "
                    f"source={row['source_gpu_count']} target={row['target_gpu_count']} "
                    f"stage1={row['stage1_sec']:.4f}s stage2={row['stage2_sec']:.4f}s "
                    f"stage3={row['stage3_sec']:.4f}s total={row['total_sec']:.4f}s "
                    f"actions={row['stage3_action_count']}",
                    flush=True,
                )

    samples = pd.DataFrame(sample_rows)
    samples.to_csv(RESULT_ROOT / "runtime_samples.csv", index=False)

    by_scenario = (
        samples.groupby(["scenario_id", "change", "desired_gpu_count"], sort=False, as_index=False)
        .agg(
            demand_scale=("demand_scale", "median"),
            source_gpu_count=("source_gpu_count", "median"),
            target_gpu_count=("target_gpu_count", "median"),
            cluster_gpu_count=("cluster_gpu_count", "median"),
            target_instances=("target_instances", "median"),
            stage1_sec=("stage1_sec", "median"),
            stage2_sec=("stage2_sec", "median"),
            stage3_sec=("stage3_sec", "median"),
            total_sec=("total_sec", "median"),
            stage3_action_count=("stage3_action_count", "median"),
        )
    )
    by_scenario.to_csv(RESULT_ROOT / "runtime_by_scenario.csv", index=False)

    by_stage = (
        samples.groupby("desired_gpu_count", sort=False, as_index=False)
        .agg(
            demand_scale=("demand_scale", "median"),
            source_gpu_count=("source_gpu_count", "median"),
            target_gpu_count=("target_gpu_count", "median"),
            cluster_gpu_count=("cluster_gpu_count", "median"),
            target_instances=("target_instances", "median"),
            stage1_sec=("stage1_sec", "median"),
            stage2_sec=("stage2_sec", "median"),
            stage3_sec=("stage3_sec", "median"),
            total_sec=("total_sec", "median"),
            stage3_action_count=("stage3_action_count", "median"),
        )
    )
    by_stage.to_csv(RESULT_ROOT / "runtime_by_stage.csv", index=False)

    plot_runtime_by_stage(by_stage, FIGURE_ROOT / "scalability_runtime_by_stage")
    plot_total_runtime_by_scenario(by_scenario, FIGURE_ROOT / "scalability_total_runtime")
    print(f"SCALABILITY_RESULT_DIR={RESULT_ROOT}")


def apply_plot_style() -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib-cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.6,
            "axes.labelsize": 8.6,
            "axes.titlesize": 8.6,
            "legend.fontsize": 7.6,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def log_ms(values_sec: pd.Series) -> list[float]:
    return [math.log10(max(float(value) * 1000.0, 1e-9)) for value in values_sec]


def log_axis_bounds(*series: list[float]) -> tuple[int, int]:
    values = [value for values in series for value in values if math.isfinite(value)]
    return int(math.floor(min(values))), int(math.ceil(max(values)))


def plot_runtime_by_stage(df: pd.DataFrame, path: Path) -> None:
    apply_plot_style()
    import matplotlib.pyplot as plt

    x = df["desired_gpu_count"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(3.35, 1.95))
    plotted: list[list[float]] = []
    for column, label in [
        ("stage1_sec", "Stage 1"),
        ("stage2_sec", "Stage 2"),
        ("stage3_sec", "Stage 3"),
    ]:
        y = log_ms(df[column])
        plotted.append(y)
        key = column.replace("_sec", "")
        ax.plot(
            x,
            y,
            marker="o",
            markersize=3.1,
            linewidth=1.15,
            color=STAGE_COLORS[key],
            label=label,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(value)) for value in x])
    ymin, ymax = log_axis_bounds(*plotted)
    ax.set_ylim(ymin, ymax + 0.25)
    ax.set_yticks(list(range(ymin, ymax + 1)))
    ax.set_xlabel("Cluster size (GPUs)")
    ax.set_ylabel("Runtime\n(log ms)")
    ax.grid(axis="both", color="#D9DEE8", linewidth=0.55, which="major")
    ax.set_axisbelow(True)
    ax.margins(x=0.03)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        borderaxespad=0.0,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=0.9,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.86), pad=0.25)
    save_fig(fig, path)


def plot_total_runtime_by_scenario(df: pd.DataFrame, path: Path) -> None:
    apply_plot_style()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.35, 1.95))
    plotted: list[list[float]] = []
    for scenario_id in SCENARIOS:
        scenario_df = df[df["scenario_id"] == scenario_id]
        x = scenario_df["desired_gpu_count"].to_numpy(dtype=float)
        y = log_ms(scenario_df["total_sec"])
        plotted.append(y)
        label = f"{scenario_id}"
        ax.plot(
            x,
            y,
            marker="o",
            markersize=3.1,
            linewidth=1.15,
            color=SCENARIO_COLORS[scenario_id],
            label=label,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(DESIRED_GPU_COUNTS)
    ax.set_xticklabels([str(value) for value in DESIRED_GPU_COUNTS])
    ymin, ymax = log_axis_bounds(*plotted)
    ax.set_ylim(ymin, ymax + 0.25)
    ax.set_yticks(list(range(ymin, ymax + 1)))
    ax.set_xlabel("Cluster size (GPUs)")
    ax.set_ylabel("Runtime\n(log ms)")
    ax.grid(axis="both", color="#D9DEE8", linewidth=0.55, which="major")
    ax.set_axisbelow(True)
    ax.margins(x=0.03)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        borderaxespad=0.0,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=0.9,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.86), pad=0.25)
    save_fig(fig, path)


TARGET_YTICK_SPACING_IN = 4.0 / 25.4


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


def save_fig(fig: Any, path: Path) -> None:
    import matplotlib.pyplot as plt

    if fig.axes:
        match_y_tick_spacing(fig, fig.axes[0])
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=FIGURE_PAD_IN)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", pad_inches=FIGURE_PAD_IN, dpi=FIGURE_DPI)
    plt.close(fig)


if __name__ == "__main__":
    main()

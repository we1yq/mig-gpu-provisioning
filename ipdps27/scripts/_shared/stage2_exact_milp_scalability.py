from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parent
RESULT_ROOT = ROOT / "results/stage2_exact_milp_scalability"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parents[1] / "algorithms"))
sys.path.insert(0, str(ROOT.parents[1] / "algorithms/slicewise"))

from migrant_core.target_materializer.exact_milp_builder import build_target_state_exact_milp  # noqa: E402
from migrant_core.target_materializer.current_guided_builder import build_target_state_current_guided_materialization  # noqa: E402
from migrant_core.transition_planner import effect_aware_dag  # noqa: E402


SCALE_POINTS = [
    ("S8", 0.32),
    ("S16", 0.755),
    ("S32", 1.557),
    ("S64", 3.24),
    ("S128", 6.52),
    ("S256", 13.15),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the scalability experiment with both current-guided and exact MILP Stage 2."
    )
    parser.add_argument(
        "--scales",
        default="all",
        help="Comma-separated scale labels, e.g. S8,S16,S32. Default: all.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Repeats per scale. Default: 1; old scalability.py used 3.",
    )
    parser.add_argument(
        "--time-limit-s",
        type=float,
        default=None,
        help="Optional Gurobi time limit for exact Stage 2.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Optional Gurobi thread count for exact Stage 2.",
    )
    parser.add_argument(
        "--skip-stage3",
        action="store_true",
        help="Only measure target materialization; skip transition planning.",
    )
    return parser.parse_args()


def selected_scales(raw: str) -> list[tuple[str, float]]:
    if raw == "all":
        return list(SCALE_POINTS)
    wanted = [item.strip() for item in raw.split(",") if item.strip()]
    by_label = dict(SCALE_POINTS)
    missing = [label for label in wanted if label not in by_label]
    if missing:
        raise ValueError(f"Unknown scale labels: {missing}")
    return [(label, by_label[label]) for label in wanted]


def extend_mock_physical_id_pool(size: int = 4000) -> None:
    from migrant_core import physical_ids
    from migrant_core.transition_planner import effect_aware_dag
    from migrant_core.transition_planner.internal import action_builder, action_simulator, state_diff

    pool = tuple(f"P{i:04d}" for i in range(size))
    physical_ids.PHYSICAL_ID_POOL = pool
    state_diff.PHYSICAL_ID_POOL = pool
    action_builder.PHYSICAL_ID_POOL = pool
    action_simulator.PHYSICAL_ID_POOL = pool
    effect_aware_dag.PHYSICAL_ID_POOL = pool


def scaled_demand(pq_module: Any, name: str, scale: float) -> dict[str, float]:
    base = pq_module.demand_for(name)
    return {workload: float(value) * float(scale) for workload, value in base.items()}


def target_instance_count(state: Any) -> int:
    return sum(
        1
        for gpu in state.real_gpus()
        for inst in gpu.instances
        if inst.profile not in {"void", "unusable"} and inst.workload is not None
    )


def materialize_current_stage2(
    *,
    pq: Any,
    milp: dict[str, Any],
    prev_state: Any,
    feasible_df: Any,
    arrival: list[float],
) -> tuple[Any, float]:
    started = time.perf_counter()
    state = build_target_state_current_guided_materialization(
        milp,
        prev_state=prev_state,
        feasible_option_df=feasible_df,
        workload_names=pq.WORKLOADS,
        arrival_rate=arrival,
        verbose=False,
    )
    return state, time.perf_counter() - started


def materialize_exact_stage2(
    *,
    pq: Any,
    milp: dict[str, Any],
    prev_state: Any,
    feasible_df: Any,
    arrival: list[float],
    time_limit_s: float | None,
    threads: int | None,
) -> tuple[Any, float]:
    started = time.perf_counter()
    state = build_target_state_exact_milp(
        milp,
        prev_state=prev_state,
        feasible_option_df=feasible_df,
        workload_names=pq.WORKLOADS,
        arrival_rate=arrival,
        time_limit_s=time_limit_s,
        threads=threads,
        verbose=False,
    )
    return state, time.perf_counter() - started


def stage3_duration_and_actions(
    *,
    pq: Any,
    source_state: Any,
    target_state: Any,
    source_demand: dict[str, float],
    target_demand: dict[str, float],
    stage_name: str,
) -> tuple[float, int, bool]:
    started = time.perf_counter()
    transition = effect_aware_dag.run(
        source_state=source_state,
        target_state=target_state,
        src_arrival=source_demand,
        tgt_arrival=target_demand,
        workload_names=pq.WORKLOADS,
        stage_name=stage_name,
        transition_demand_policy="min",
    )
    elapsed = time.perf_counter() - started
    action_count = len(transition.get("executed_actions") or [])
    return elapsed, int(action_count), bool(transition.get("reached_target"))


def row_for_state(
    *,
    pq: Any,
    scale_label: str,
    repeat: int,
    demand_scale: float,
    method: str,
    source_state: Any,
    source_demand: dict[str, float],
    target_state: Any,
    target_demand: dict[str, float],
    stage1_sec: float,
    stage2_sec: float,
    skip_stage3: bool,
) -> dict[str, Any]:
    if skip_stage3:
        stage3_sec = 0.0
        action_count = 0
        reached_target = ""
    else:
        stage3_sec, action_count, reached_target = stage3_duration_and_actions(
            pq=pq,
            source_state=source_state,
            target_state=target_state,
            source_demand=source_demand,
            target_demand=target_demand,
            stage_name=f"stage2_exact_scalability_{scale_label}_r{repeat}_{method}",
        )
    metrics = target_state.metadata.get("build_metrics", {}) or {}
    return {
        "scale_label": scale_label,
        "repeat": int(repeat),
        "demand_scale": float(demand_scale),
        "method": method,
        "source_gpu_count": len(source_state.real_gpus()),
        "target_gpu_count": len(target_state.real_gpus()),
        "target_instances": target_instance_count(target_state),
        "stage1_sec": float(stage1_sec),
        "stage2_sec": float(stage2_sec),
        "stage3_sec": float(stage3_sec),
        "total_sec": float(stage1_sec + stage2_sec + stage3_sec),
        "stage3_action_count": int(action_count),
        "reached_target": reached_target,
        "solver_status": str(metrics.get("solver_status", "")),
        "optimality_proven": metrics.get("optimality_proven", ""),
        "mip_gap": metrics.get("mip_gap", ""),
        "num_vars": metrics.get("num_vars", ""),
        "num_constraints": metrics.get("num_constraints", ""),
        "demand_type_count": metrics.get("demand_type_count", ""),
    }


def failed_row(
    *,
    scale_label: str,
    repeat: int,
    demand_scale: float,
    method: str,
    source_state: Any,
    stage1_sec: float,
    failed_error: str,
) -> dict[str, Any]:
    return {
        "scale_label": scale_label,
        "repeat": int(repeat),
        "demand_scale": float(demand_scale),
        "method": method,
        "source_gpu_count": len(source_state.real_gpus()),
        "target_gpu_count": "",
        "target_instances": "",
        "stage1_sec": float(stage1_sec),
        "stage2_sec": "",
        "stage3_sec": "",
        "total_sec": "",
        "stage3_action_count": "",
        "reached_target": False,
        "solver_status": "FAILED",
        "optimality_proven": False,
        "mip_gap": "",
        "num_vars": "",
        "num_constraints": "",
        "demand_type_count": "",
        "failed_error": failed_error,
    }


def main() -> None:
    import plan_quality_controlled as pq

    args = parse_args()
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    extend_mock_physical_id_pool()

    feasible_df = pq.build_feasible_option_df()
    rows: list[dict[str, Any]] = []

    for scale_label, scale in selected_scales(args.scales):
        for repeat in range(args.repeats):
            source_demand = scaled_demand(pq, "base_mix", scale)
            target_demand = scaled_demand(pq, "scaled_mix", scale)

            source_round = pq.run_ours_target(
                scenario_id=f"stage2_exact_scalability_{scale_label}_r{repeat}_source",
                demand=source_demand,
                feasible_df=feasible_df,
                prev_state=None,
            )

            arrival = [float(target_demand[workload]) for workload in pq.WORKLOADS]
            stage1_started = time.perf_counter()
            milp = pq.solve_milp_gurobi_batch_unified(
                feasible_df,
                arrival,
                n_workloads=len(pq.WORKLOADS),
                verbose=False,
                apply_option_pruning=False,
            )
            stage1_sec = time.perf_counter() - stage1_started
            if not milp.get("feasible"):
                raise RuntimeError(f"Stage 1 infeasible for {scale_label}: {milp.get('status')}")

            current_state, current_stage2_sec = materialize_current_stage2(
                pq=pq,
                milp=milp,
                prev_state=source_round.state,
                feasible_df=feasible_df,
                arrival=arrival,
            )
            current_row = row_for_state(
                pq=pq,
                scale_label=scale_label,
                repeat=repeat,
                demand_scale=scale,
                method="current_stage2",
                source_state=source_round.state,
                source_demand=source_demand,
                target_state=current_state,
                target_demand=target_demand,
                stage1_sec=stage1_sec,
                stage2_sec=current_stage2_sec,
                skip_stage3=args.skip_stage3,
            )
            rows.append(current_row)
            print(
                f"{scale_label} r{repeat} current_stage2: "
                f"target_gpus={current_row['target_gpu_count']} "
                f"stage2={current_stage2_sec:.4f}s stage3={current_row['stage3_sec']:.4f}s",
                flush=True,
            )

            try:
                exact_state, exact_stage2_sec = materialize_exact_stage2(
                    pq=pq,
                    milp=milp,
                    prev_state=source_round.state,
                    feasible_df=feasible_df,
                    arrival=arrival,
                    time_limit_s=args.time_limit_s,
                    threads=args.threads,
                )
                exact_row = row_for_state(
                    pq=pq,
                    scale_label=scale_label,
                    repeat=repeat,
                    demand_scale=scale,
                    method="exact_milp_stage2",
                    source_state=source_round.state,
                    source_demand=source_demand,
                    target_state=exact_state,
                    target_demand=target_demand,
                    stage1_sec=stage1_sec,
                    stage2_sec=exact_stage2_sec,
                    skip_stage3=args.skip_stage3,
                )
                rows.append(exact_row)
                print(
                    f"{scale_label} r{repeat} exact_milp_stage2: "
                    f"target_gpus={exact_row['target_gpu_count']} "
                    f"stage2={exact_stage2_sec:.4f}s stage3={exact_row['stage3_sec']:.4f}s "
                    f"status={exact_row['solver_status']} vars={exact_row['num_vars']}",
                    flush=True,
                )
            except Exception as exc:
                row = failed_row(
                    scale_label=scale_label,
                    repeat=repeat,
                    demand_scale=scale,
                    method="exact_milp_stage2",
                    source_state=source_round.state,
                    stage1_sec=stage1_sec,
                    failed_error=f"{type(exc).__name__}: {exc}",
                )
                rows.append(row)
                print(f"{scale_label} r{repeat} exact_milp_stage2: FAILED {row['failed_error']}", flush=True)

            pd.DataFrame(rows).to_csv(RESULT_ROOT / "samples.csv", index=False)

    samples = pd.DataFrame(rows)
    samples.to_csv(RESULT_ROOT / "samples.csv", index=False)
    ok = samples[pd.to_numeric(samples["stage2_sec"], errors="coerce").notna()].copy()
    if not ok.empty:
        for column in ["stage1_sec", "stage2_sec", "stage3_sec", "total_sec", "target_gpu_count", "target_instances", "stage3_action_count"]:
            ok[column] = pd.to_numeric(ok[column], errors="coerce")
        summary = (
            ok.groupby(["scale_label", "method"], sort=False, as_index=False)
            .agg(
                demand_scale=("demand_scale", "median"),
                source_gpu_count=("source_gpu_count", "median"),
                target_gpu_count=("target_gpu_count", "median"),
                target_instances=("target_instances", "median"),
                stage1_sec=("stage1_sec", "median"),
                stage2_sec=("stage2_sec", "median"),
                stage3_sec=("stage3_sec", "median"),
                total_sec=("total_sec", "median"),
                stage3_action_count=("stage3_action_count", "median"),
                solver_status=("solver_status", "last"),
                optimality_proven=("optimality_proven", "last"),
                mip_gap=("mip_gap", "last"),
                num_vars=("num_vars", "last"),
                num_constraints=("num_constraints", "last"),
                demand_type_count=("demand_type_count", "last"),
            )
        )
        summary.to_csv(RESULT_ROOT / "summary.csv", index=False)

    print(f"STAGE2_EXACT_MILP_SCALABILITY_RESULT_DIR={RESULT_ROOT}")


if __name__ == "__main__":
    main()

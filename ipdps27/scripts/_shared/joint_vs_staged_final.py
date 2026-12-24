"""Compare final staged SliceWise with an objective-aligned joint MILP."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
RESULT_ROOT = ROOT / "results/joint_vs_staged_final"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parents[1] / "algorithms"))
sys.path.insert(0, str(ROOT.parents[1] / "algorithms/slicewise"))

import plan_quality_controlled as pq  # noqa: E402
from gpu_budget_frontier_joint import point_metrics, run_stage3, write_csv  # noqa: E402
from industrial_transition_probe import industrial_scenarios  # noqa: E402
from migrant_core.allocation_optimizer.joint_stage1_stage2_milp import (  # noqa: E402
    solve_joint_stage1_stage2_milp,
)
from stage2_exact_milp_scalability import (  # noqa: E402
    extend_mock_physical_id_pool,
    scaled_demand,
    selected_scales,
)
from stage2_weighted_dag_makespan_legacy_t import (  # noqa: E402
    empirical_action_weights,
)


def model_metrics_staged(round_result: Any) -> dict[str, Any]:
    stage1 = round_result.milp
    stage2 = dict(round_result.state.metadata.get("build_metrics", {}) or {})
    return {
        "solver_status": stage2.get("solver_status", ""),
        "optimality_proven": stage2.get("optimality_proven", ""),
        "mip_gap": stage2.get("mip_gap", ""),
        "gurobi_threads": stage2.get("gurobi_threads", ""),
        "gurobi_seed": stage2.get("gurobi_seed", ""),
        "configured_mip_gap": stage2.get("configured_mip_gap", ""),
        "stage1_gurobi_threads": stage1.get("gurobi_threads", ""),
        "stage1_gurobi_seed": stage1.get("gurobi_seed", ""),
        "stage1_configured_mip_gap": stage1.get("configured_mip_gap", ""),
        "stage1_vars": stage1.get("num_vars", ""),
        "stage1_constraints": stage1.get("num_constraints", ""),
        "stage1_nodes": stage1.get("node_count", ""),
        "stage2_vars": stage2.get("num_vars", ""),
        "stage2_constraints": stage2.get("num_constraints", ""),
        "stage2_nodes": stage2.get("node_count", ""),
        "joint_vars": "",
        "joint_constraints": "",
        "joint_nodes": "",
        "objective_order": ",".join(stage2.get("objective_order", ())),
        "optimization_mode": "staged",
    }


def model_metrics_joint(state: Any) -> dict[str, Any]:
    metrics = dict(state.metadata.get("build_metrics", {}) or {})
    return {
        "solver_status": metrics.get("solver_status", ""),
        "optimality_proven": metrics.get("optimality_proven", ""),
        "mip_gap": metrics.get("mip_gap", ""),
        "gurobi_threads": metrics.get("gurobi_threads", ""),
        "gurobi_seed": metrics.get("gurobi_seed", ""),
        "configured_mip_gap": metrics.get("configured_mip_gap", ""),
        "stage1_gurobi_threads": "",
        "stage1_gurobi_seed": "",
        "stage1_configured_mip_gap": "",
        "stage1_vars": "",
        "stage1_constraints": "",
        "stage1_nodes": "",
        "stage2_vars": "",
        "stage2_constraints": "",
        "stage2_nodes": "",
        "joint_vars": metrics.get("num_vars", ""),
        "joint_constraints": metrics.get("num_constraints", ""),
        "joint_nodes": metrics.get("node_count", ""),
        "objective_order": ",".join(metrics.get("objective_order", ())),
        "optimization_mode": metrics.get("optimization_mode", ""),
    }


def unusable_fragment_slices(state: Any) -> int:
    return sum(
        int(inst.end) - int(inst.start)
        for gpu in state.real_gpus()
        for inst in gpu.instances
        if inst.profile == "unusable"
    )


def solve_joint(
    *,
    scenario_id: str,
    demand: dict[str, float],
    feasible_df: Any,
    source_state: Any,
    gpu_count: int,
    time_limit_s: float | None,
    fix_gpu_count: bool,
    method: str,
) -> tuple[Any, Any, float]:
    started = time.perf_counter()
    state = solve_joint_stage1_stage2_milp(
        scenario_id=scenario_id,
        demand=demand,
        feasible_option_df=feasible_df,
        prev_state=source_state,
        max_gpu_count=gpu_count,
        fix_gpu_count=fix_gpu_count,
        enforce_max_gpu_count=fix_gpu_count,
        time_limit_s=time_limit_s,
        mip_gap=0.0,
        objective_order=("exact_workload",),
        optimization_mode="gpu_first",
        conservative_3g_mu=True,
        verbose=False,
    )
    elapsed = time.perf_counter() - started
    metrics = dict(state.metadata.get("build_metrics", {}) or {})
    if not metrics.get("optimality_proven"):
        raise RuntimeError(
            f"joint MILP not optimal for {scenario_id}: {metrics.get('solver_status')}"
        )
    result = pq.cluster_state_to_allocation_result(
        method=method,
        scenario_id=scenario_id,
        state=state,
        runtime_sec=elapsed,
        stage_runtime_sec={"joint_stage1_stage2_sec": elapsed},
        metadata=metrics,
    )
    return result, state, elapsed


def comparison_rows(
    *,
    scenario_id: str,
    change: str,
    source_demand: dict[str, float],
    target_demand: dict[str, float],
    feasible_df: Any,
    time_limit_s: float | None,
    weights: dict[str, dict[str, float]],
    model_route_weights: dict[str, float],
    kind: str,
    demand_scale: float | str = "",
    repeat: int = 0,
    joint_variants: tuple[str, ...] = ("free",),
) -> list[dict[str, Any]]:
    source = pq.run_ours_target(
        scenario_id=f"{scenario_id}_r{repeat}_source",
        demand=source_demand,
        feasible_df=feasible_df,
        prev_state=None,
    )
    staged = pq.run_ours_target(
        scenario_id=f"{scenario_id}_r{repeat}_staged",
        demand=target_demand,
        feasible_df=feasible_df,
        prev_state=source.state,
    )
    gpu_min = int(staged.result.gpu_count)
    rows: list[dict[str, Any]] = []
    methods: list[tuple[str, Any, Any, float, dict[str, Any]]] = [
        (
            "slicewise_staged",
            staged.result,
            staged.state,
            staged.stage1_sec + staged.stage2_sec,
            model_metrics_staged(staged),
        ),
    ]
    for variant in joint_variants:
        method = "joint_milp_fixed" if variant == "fixed" else "joint_milp_free"
        joint_result, joint_state, joint_sec = solve_joint(
            scenario_id=f"{scenario_id}_r{repeat}_{variant}",
            demand=target_demand,
            feasible_df=feasible_df,
            source_state=source.state,
            gpu_count=gpu_min,
            time_limit_s=time_limit_s,
            fix_gpu_count=variant == "fixed",
            method=method,
        )
        methods.append(
            (
                method,
                joint_result,
                joint_state,
                joint_sec,
                model_metrics_joint(joint_state),
            )
        )
    for method, target, target_state, solve_sec, complexity in methods:
        plan = run_stage3(
            transition_id=scenario_id,
            method=method,
            source_state=source.state,
            target_state=target_state,
            source_demand=source_demand,
            target_demand=target_demand,
        )
        row = point_metrics(
            transition_id=scenario_id,
            change=change,
            method=method,
            gpu_min=gpu_min,
            budget=gpu_min,
            source=source.result,
            target=target,
            source_state=source.state,
            target_state=target_state,
            plan=plan,
            solve_sec=solve_sec,
            solver_metrics=complexity,
            weights=weights,
            model_route_weights=model_route_weights,
        )
        row.update(complexity)
        row.update(
            {
                "experiment_kind": kind,
                "demand_scale": demand_scale,
                "repeat": int(repeat),
                "stage1_sec": staged.stage1_sec if method == "slicewise_staged" else "",
                "stage2_sec": staged.stage2_sec if method == "slicewise_staged" else "",
                "unusable_fragment_slices": unusable_fragment_slices(target_state),
                "service_min_ratio": pq.service_rate_coverage(target, target_demand)[0],
            }
        )
        rows.append(row)

    print(
        f"{scenario_id} r{repeat}: "
        + "; ".join(
            f"{row['method']}={row['target_gpu_count']}g/"
            f"{row['target_solve_sec']:.3f}s/{row['preserved_placements']}p/"
            f"{row['solver_status']}"
            for row in rows
        ),
        flush=True,
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("controlled", "scaling", "all"), default="all")
    parser.add_argument("--transitions", default="", help="comma-separated T IDs")
    parser.add_argument("--scales", default="S8,S16,S32,S64")
    parser.add_argument(
        "--time-limit",
        type=float,
        default=600.0,
        help="Joint MILP time limit per solve (default: 600 seconds)",
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--joint-variants",
        default="free",
        help="comma-separated joint modes: fixed and/or free",
    )
    args = parser.parse_args()

    joint_variants = tuple(item.strip() for item in args.joint_variants.split(",") if item.strip())
    unknown_variants = set(joint_variants) - {"fixed", "free"}
    if not joint_variants or unknown_variants:
        raise ValueError(f"Invalid --joint-variants: {args.joint_variants}")

    extend_mock_physical_id_pool()
    feasible_df = pq.build_feasible_option_df()
    weights, model_route_weights, weight_rows = empirical_action_weights()
    out_dir = RESULT_ROOT / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    controlled: list[dict[str, Any]] = []
    scaling: list[dict[str, Any]] = []

    if args.mode in {"controlled", "all"}:
        scenarios, transitions = industrial_scenarios()
        wanted = {item.strip() for item in args.transitions.split(",") if item.strip()}
        for transition_id, change, source_key, target_key in transitions:
            if wanted and transition_id not in wanted:
                continue
            for repeat in range(int(args.repeats)):
                controlled.extend(
                    comparison_rows(
                        scenario_id=transition_id,
                        change=change,
                        source_demand=scenarios[source_key],
                        target_demand=scenarios[target_key],
                        feasible_df=feasible_df,
                        time_limit_s=args.time_limit,
                        weights=weights,
                        model_route_weights=model_route_weights,
                        kind="controlled",
                        repeat=repeat,
                        joint_variants=joint_variants,
                    )
                )
                write_csv(out_dir / "controlled.csv", controlled)

    if args.mode in {"scaling", "all"}:
        for scale_label, scale in selected_scales(args.scales):
            for repeat in range(int(args.repeats)):
                scaling.extend(
                    comparison_rows(
                        scenario_id=scale_label,
                        change="base_mix_to_scaled_mix",
                        source_demand=scaled_demand(pq, "base_mix", scale),
                        target_demand=scaled_demand(pq, "scaled_mix", scale),
                        feasible_df=feasible_df,
                        time_limit_s=args.time_limit,
                        weights=weights,
                        model_route_weights=model_route_weights,
                        kind="scaling",
                        demand_scale=scale,
                        repeat=repeat,
                        joint_variants=joint_variants,
                    )
                )
                write_csv(out_dir / "scaling.csv", scaling)

    write_csv(out_dir / "controlled.csv", controlled)
    write_csv(out_dir / "scaling.csv", scaling)
    write_csv(out_dir / "empirical_action_weights.csv", weight_rows)
    (RESULT_ROOT / "latest_path.txt").write_text(str(out_dir) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()

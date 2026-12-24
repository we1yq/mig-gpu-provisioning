from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
ALGORITHM_ROOT = ROOT.parents[1] / "algorithms"
PLANNER_ROOT = ALGORITHM_ROOT / "slicewise"
PROFILE_CSV = REPO_ROOT / "profile/current/figures/figure2_2_raw_data.csv"
RESULT_ROOT = ROOT / "results/plan_quality"
FIGURE_ROOT = ROOT / "figures"
FIGURE_PAD_IN = 0.01
FIGURE_DPI = 300
SINGLE_COL_WIDTH_IN = 3.35
SIDE_LEGEND_WIDTH_IN = 4.15
SIDE_LEGEND_WIDE_WIDTH_IN = 4.45
DOUBLE_COL_WIDTH_IN = 7.15

sys.path.insert(0, str(ALGORITHM_ROOT))
sys.path.insert(0, str(PLANNER_ROOT))

from baselines.common import (  # noqa: E402
    AllocationResult,
    GPUAllocation,
    ServingOption,
    WorkloadInstance,
    covered_throughput,
)
from baselines.affinity_first import allocate_affinity_first_parvagpu  # noqa: E402
from baselines.jormungandr_round import plan_jormungandr_round  # noqa: E402
from baselines.parvagpu import allocate_parvagpu_mig  # noqa: E402
from migrant_core.allocation_optimizer.milp_solver import solve_milp_gurobi_batch_unified  # noqa: E402
from migrant_core.state import ClusterState, GPUState, MigInstance  # noqa: E402
from migrant_core.target_materializer.target_builder import build_target_state_from_milp  # noqa: E402
from migrant_core.transition_planner import effect_aware_dag  # noqa: E402
from stage1_inputs import (  # noqa: E402
    STAGE1_CONTINUITY_OBJECTIVE,
    STAGE1_PREFER_FEWEST_SLICES,
    build_milp_warm_start_from_current_allocation,
    conservative_3g_option_dataframe,
)


WORKLOADS = [
    "resnet50_image",
    "vgg16_image",
    "vit_base_image",
    "gpt2_p64_o64",
    "gpt2_p512_o512",
    "llama_p1024_o128",
    "llama_p2048_o64",
]

WORKLOAD_LABELS = {
    "resnet50_image": "ResNet50",
    "vgg16_image": "VGG16",
    "vit_base_image": "ViT-base",
    "gpt2_p64_o64": "GPT-2 p64/o64",
    "gpt2_p512_o512": "GPT-2 p512/o512",
    "llama_p1024_o128": "Llama p1024/o128",
    "llama_p2048_o64": "Llama p2048/o64",
}

PROFILE_SIZE = {"1g": 1, "2g": 2, "3g": 3, "4g": 4, "7g": 7}
PROFILE_ORDER = ("1g", "2g", "3g", "4g", "7g")


TRACE_SCENARIOS = {
    "base_mix": {
        "resnet50_image": 1467.169811,
        "vgg16_image": 644.124337,
        "vit_base_image": 597.173456,
        "gpt2_p64_o64": 3.909060,
        "gpt2_p512_o512": 4.118946,
        "llama_p1024_o128": 0.210273,
        "llama_p2048_o64": 0.756503,
    },
    "scaled_mix": {
        "resnet50_image": 2499.622642,
        "vgg16_image": 1271.872631,
        "vit_base_image": 730.390549,
        "gpt2_p64_o64": 14.183916,
        "gpt2_p512_o512": 6.145794,
        "llama_p1024_o128": 6.073183,
        "llama_p2048_o64": 0.491089,
    },
    "flexible_heavy": {
        "resnet50_image": 2390.943396,
        "vgg16_image": 627.748294,
        "vit_base_image": 712.154780,
        "gpt2_p64_o64": 19.789617,
        "gpt2_p512_o512": 2.732370,
        "llama_p1024_o128": 0.136059,
        "llama_p2048_o64": 0.082321,
    },
    "constrained_heavy": {
        "resnet50_image": 1575.849057,
        "vgg16_image": 469.446550,
        "vit_base_image": 776.075950,
        "gpt2_p64_o64": 0.027146,
        "gpt2_p512_o512": 0.150892,
        "llama_p1024_o128": 15.325202,
        "llama_p2048_o64": 1.625134,
    },
    "long_llama_shape": {
        "resnet50_image": 2173.584906,
        "vgg16_image": 425.777104,
        "vit_base_image": 651.304897,
        "gpt2_p64_o64": 0.162878,
        "gpt2_p512_o512": 2.736449,
        "llama_p1024_o128": 0.086583,
        "llama_p2048_o64": 2.326283,
    },
    "without_llama2048": {
        "resnet50_image": 1467.169811,
        "vgg16_image": 644.124337,
        "vit_base_image": 597.173456,
        "gpt2_p64_o64": 3.909060,
        "gpt2_p512_o512": 4.118946,
        "llama_p1024_o128": 0.210273,
        "llama_p2048_o64": 0.0,
    },
}


TRANSITIONS = [
    ("T0", "Balanced scale-up", "base_mix", "scaled_mix"),
    ("T1", "Balanced scale-down", "scaled_mix", "base_mix"),
    ("T2", "Constrained pressure up", "base_mix", "constrained_heavy"),
    ("T3", "Constrained pressure down", "constrained_heavy", "base_mix"),
    ("T4", "Flexible pressure up", "base_mix", "flexible_heavy"),
    ("T5", "Flexible-to-constrained", "flexible_heavy", "constrained_heavy"),
    ("T6", "Constrained-to-flexible", "constrained_heavy", "flexible_heavy"),
    ("T7", "Language shape shift", "base_mix", "long_llama_shape"),
    ("T8", "Workload arrival", "without_llama2048", "base_mix"),
    ("T9", "Workload departure", "base_mix", "without_llama2048"),
]


PROFILE_ROWS = {
    "resnet50_image": ("ResNet50", "B=64", 64, "vision", ("1g", "2g", "3g", "4g", "7g")),
    "vgg16_image": ("VGG16", "B=64", 64, "vision", ("1g", "2g", "3g", "4g", "7g")),
    "vit_base_image": ("ViT-base", "B=64", 64, "vision", ("1g", "2g", "3g", "4g", "7g")),
    "gpt2_p64_o64": ("GPT-2 medium", "p64/o64", 1, "llm", ("1g", "2g", "3g", "4g", "7g")),
    "gpt2_p512_o512": ("GPT-2 medium", "p512/o512", 1, "llm", ("1g", "2g", "3g", "4g", "7g")),
    # Treat the Llama request classes as large-profile-constrained for this
    # controlled experiment after SLO filtering.
    "llama_p1024_o128": ("Llama-3.2-3B", "p1024/o128", 1, "llm", ("3g", "4g", "7g")),
    "llama_p2048_o64": ("Llama-3.2-3B", "p2048/o64", 1, "llm", ("3g", "4g", "7g")),
}


@dataclass
class OursRound:
    result: AllocationResult
    state: ClusterState
    milp: dict[str, Any]
    stage1_sec: float
    stage2_sec: float


def main() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)

    feasible_df = build_feasible_option_df()
    options = serving_options_from_df(feasible_df)

    write_catalog(feasible_df)
    write_scenario_table()

    rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    service_rows: list[dict[str, Any]] = []
    gpu_preservation_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    transition_gpu_rows: list[dict[str, Any]] = []
    affinity_rows: list[dict[str, Any]] = []
    raw_debug: dict[str, Any] = {}
    current_cache: dict[tuple[tuple[str, float], ...], OursRound] = {}

    for transition_id, change, source_key, target_key in TRANSITIONS:
        source_demand = demand_for(source_key)
        target_demand = demand_for(target_key)
        current = current_cache.get(demand_key(source_demand))
        if current is None:
            current = run_ours_target(
                scenario_id=f"{transition_id}_source",
                demand=source_demand,
                feasible_df=feasible_df,
                prev_state=None,
            )
            current_cache[demand_key(source_demand)] = current

        method_results: dict[str, AllocationResult] = {"current": current.result}

        ours_start = time.perf_counter()
        ours_target = run_ours_target(
            scenario_id=transition_id,
            demand=target_demand,
            feasible_df=feasible_df,
            prev_state=current.state,
        )
        stage3_start = time.perf_counter()
        ours_transition = effect_aware_dag.run(
            source_state=current.state,
            target_state=ours_target.state,
            src_arrival=source_demand,
            tgt_arrival=target_demand,
            workload_names=WORKLOADS,
            stage_name=f"{transition_id}_ours_stage3",
            transition_demand_policy="min",
        )
        stage3_sec = time.perf_counter() - stage3_start
        ours_total_sec = time.perf_counter() - ours_start
        method_results["ours"] = ours_target.result

        parva = allocate_parvagpu_mig(
            scenario_id=transition_id,
            demand=target_demand,
            options=options,
        )
        method_results["parvagpu_mig"] = parva

        affinity = allocate_affinity_first_parvagpu(
            scenario_id=transition_id,
            demand=target_demand,
            options=options,
            source_alloc=current.result,
        )
        method_results["affinity_first_parvagpu"] = affinity

        jorm = plan_jormungandr_round(
            scenario_id=transition_id,
            demand=target_demand,
            options=options,
            source_alloc=current.result,
            source_demand=source_demand,
            workload_names=WORKLOADS,
            transition_id=f"{transition_id}_jormungandr",
        )
        jorm_target = jorm["target_allocation"]
        method_results["jormungandr"] = jorm_target
        jorm_stage_runtime = jorm.get("stage_runtime_sec", {}) or {}

        for method, runtime_sec in [
            ("ours", ours_target.stage1_sec + ours_target.stage2_sec),
            ("affinity_first_parvagpu", affinity.runtime_sec),
            ("parvagpu_mig", parva.runtime_sec),
            ("jormungandr", float(jorm_stage_runtime.get("allocator_sec", jorm_target.runtime_sec))),
        ]:
            runtime_rows.append(
                {
                    "transition": transition_id,
                    "change": change,
                    "scope": "target_allocation",
                    "method": method,
                    "runtime_sec": float(runtime_sec),
                    "runtime_ms": float(runtime_sec) * 1000.0,
                }
            )
        for method, runtime_sec in [
            ("ours", ours_target.stage1_sec + ours_target.stage2_sec + stage3_sec),
            (
                "jormungandr",
                float(
                    jorm_stage_runtime.get(
                        "allocator_plus_deployer_sec",
                        float(jorm_stage_runtime.get("allocator_sec", jorm_target.runtime_sec))
                        + float(jorm_stage_runtime.get("deployer_sec", 0.0)),
                    )
                ),
            ),
        ]:
            runtime_rows.append(
                {
                    "transition": transition_id,
                    "change": change,
                    "scope": "transition_plan",
                    "method": method,
                    "runtime_sec": float(runtime_sec),
                    "runtime_ms": float(runtime_sec) * 1000.0,
                }
            )

        raw_debug[transition_id] = {
            "change": change,
            "source": source_key,
            "target": target_key,
            "source_demand": source_demand,
            "target_demand": target_demand,
            "ours_milp": summarize_milp(ours_target.milp),
            "ours_stage3_summary": {
                "reached_target": ours_transition.get("reached_target"),
                "elapsed_sec": ours_transition.get("elapsed_sec"),
                "peak_active_gpu": ours_transition.get("peak_active_gpu"),
                "fine_action_count": len(ours_transition.get("executed_actions", [])),
                "action_counts": dict(Counter(str(a.get("type")) for a in ours_transition.get("executed_actions", []))),
            },
            "affinity_first_summary": {
                "runtime_sec": affinity.runtime_sec,
                "metadata": affinity.metadata,
            },
            "jormungandr_stage_summary": {
                "runtime_sec": jorm.get("runtime_sec"),
                "stage_runtime_sec": jorm.get("stage_runtime_sec"),
                "peak_active_gpu": (jorm.get("transition_plan") or {}).get("peak_active_gpu"),
                "fine_action_count": len((jorm.get("transition_plan") or {}).get("fine_actions", [])),
                "action_counts": (jorm.get("transition_plan") or {}).get("action_counts", {}),
            },
        }

        for method, result in [
            ("ours", ours_target.result),
            ("affinity_first_parvagpu", affinity),
            ("parvagpu_mig", parva),
            ("jormungandr", jorm_target),
        ]:
            sim = allocation_similarity(current.result, result)
            gpu_pres = gpu_preservation(current.result, result)
            min_cov, cov_by_workload = service_rate_coverage(result, target_demand)
            runtime_sec = {
                "ours": ours_total_sec,
                "affinity_first_parvagpu": affinity.runtime_sec,
                "parvagpu_mig": parva.runtime_sec,
                "jormungandr": float(jorm.get("runtime_sec", jorm_target.runtime_sec)),
            }[method]
            rows.append(
                {
                    "transition": transition_id,
                    "change": change,
                    "method": method,
                    "feasible": bool(result.feasible),
                    "gpu_count": result.gpu_count,
                    "allocated_slices": result.allocated_slices,
                    "slice_utilization": result.slice_utilization,
                    "placement_similarity": sim["placement_similarity"],
                    "partition_similarity": sim["partition_similarity"],
                    "exact_workload_similarity": sim["exact_workload_similarity"],
                    "whole_gpu_preservation": gpu_pres["same_gpu_exact_ratio"],
                    "same_partition_only_similarity": sim["same_partition_only_similarity"],
                    "instance_similarity": sim["instance_similarity"],
                    "target_instances": sim["target_instances"],
                    "preserved_placements": sim["preserved_placements"],
                    "same_partitions": sim["same_partitions"],
                    "same_partition_workload_changed": sim["same_partition_workload_changed"],
                    "runtime_sec": runtime_sec,
                    "stage1_sec": ours_target.stage1_sec if method == "ours" else "",
                    "stage2_sec": ours_target.stage2_sec if method == "ours" else "",
                    "stage3_sec": stage3_sec if method == "ours" else "",
                    "min_expected_service_rate_ratio": min_cov,
                }
            )
            gpu_preservation_rows.append(
                {
                    "transition": transition_id,
                    "change": change,
                    "method": method,
                    **gpu_pres,
                }
            )
            for workload, ratio in cov_by_workload.items():
                service_rows.append(
                    {
                        "transition": transition_id,
                        "change": change,
                        "method": method,
                        "workload": workload,
                        "label": WORKLOAD_LABELS[workload],
                        "coverage_ratio": ratio,
                    }
                )

        affinity_rows.append(
            affinity_contribution_row(
                transition=transition_id,
                change=change,
                current=current.result,
                target_demand=target_demand,
                options=options,
                targets={
                    "ours": ours_target.result,
                    "affinity_first_parvagpu": affinity,
                    "parvagpu_mig": parva,
                    "jormungandr": jorm_target,
                },
            )
        )

        for method, transition_plan in [
            ("ours", ours_transition),
            ("jormungandr", jorm.get("transition_plan")),
        ]:
            executed_actions = (transition_plan or {}).get("executed_actions", [])
            abstract = paper_action_counts(method, executed_actions)
            fine_counts = {}
            if transition_plan:
                fine_counts = dict(Counter(str(a.get("type")) for a in executed_actions))
            action_rows.append(
                {
                    "transition": transition_id,
                    "change": change,
                    "method": method,
                    **abstract,
                    "fine_action_count": len(executed_actions),
                    "fine_action_counts_json": json.dumps(fine_counts, sort_keys=True),
                }
            )
        for method, target_result, transition_plan in [
            ("ours", ours_target.result, ours_transition),
            ("jormungandr", jorm_target, jorm.get("transition_plan")),
        ]:
            transition_gpu_rows.append(
                {
                    "transition": transition_id,
                    "change": change,
                    "method": method,
                    **transition_gpu_overhead_counts(current.result, target_result, transition_plan),
                }
            )

    write_csv(RESULT_ROOT / "summary.csv", rows)
    write_csv(RESULT_ROOT / "abstract_action_counts.csv", action_rows)
    write_csv(RESULT_ROOT / "service_rate_coverage.csv", service_rows)
    write_csv(RESULT_ROOT / "gpu_preservation.csv", gpu_preservation_rows)
    write_csv(RESULT_ROOT / "runtime.csv", runtime_rows)
    write_csv(RESULT_ROOT / "transition_extra_gpus.csv", transition_gpu_rows)
    write_csv(RESULT_ROOT / "affinity_contribution.csv", affinity_rows)
    with (RESULT_ROOT / "debug_raw.json").open("w", encoding="utf-8") as fh:
        json.dump(raw_debug, fh, indent=2, sort_keys=True)

    plot_all(rows, action_rows, service_rows, gpu_preservation_rows, runtime_rows, transition_gpu_rows)
    print(f"Wrote results to {RESULT_ROOT}")
    print(f"Wrote figures to {FIGURE_ROOT}")


def demand_for(name: str) -> dict[str, float]:
    row = TRACE_SCENARIOS[name]
    return {workload: float(row[workload]) for workload in WORKLOADS}


def demand_key(demand: dict[str, float]) -> tuple[tuple[str, float], ...]:
    return tuple((workload, round(float(demand[workload]), 6)) for workload in WORKLOADS)


CATALOG_ENV = "SLICEWISE_CATALOG_CSV"
CATALOG_COLUMNS = ["opt_idx", "w_idx", "workload", "family", "batch", "profile", "profile_size", "mu"]


def build_feasible_option_df():
    """Serving catalog for every experiment.

    SLICEWISE_CATALOG_CSV names a catalog CSV (catalog.csv layout, e.g.
    k8s-extension-go/experiments/three-gpu-live-20260926/catalog_newest_v2.csv);
    without it the measured profile/current catalog is rebuilt.
    """
    path = os.environ.get(CATALOG_ENV)
    if not path:
        from measured_multibatch_catalog import build_catalog

        return build_catalog()[0]
    import pandas as pd

    df = pd.read_csv(path)
    missing = [column for column in CATALOG_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"{path}: catalog is missing columns {missing}")
    if list(df["opt_idx"]) != list(range(len(df))):
        raise ValueError(f"{path}: opt_idx must be 0..n-1 in row order")
    w_order = df.groupby("w_idx")["workload"].first().sort_index().tolist()
    if w_order != WORKLOADS or df.groupby("workload")["w_idx"].nunique().max() != 1:
        raise ValueError(f"{path}: w_idx must map to {WORKLOADS}, got {w_order}")
    if not (df["mu"] > 0).all():
        raise ValueError(f"{path}: every mu must be positive")
    return df.reset_index(drop=True)


def build_legacy_single_batch_option_df():
    """Historical input only; never used by the formal multibatch rerun."""
    import pandas as pd

    raw = pd.read_csv(PROFILE_CSV)
    rows = []
    opt_idx = 0
    for w_idx, workload in enumerate(WORKLOADS):
        model, curve, batch, family, allowed_profiles = PROFILE_ROWS[workload]
        match = raw[(raw["model"] == model) & (raw["curve"] == curve)]
        if match.empty:
            raise RuntimeError(f"missing profile row for {workload}: {model} {curve}")
        record = match.iloc[0]
        for profile in allowed_profiles:
            value = record[profile]
            if value == "" or (isinstance(value, float) and math.isnan(value)):
                continue
            mu = float(value)
            if mu <= 0:
                continue
            rows.append(
                {
                    "opt_idx": opt_idx,
                    "w_idx": w_idx,
                    "workload": workload,
                    "family": family,
                    "batch": int(batch),
                    "profile": profile,
                    "mu": mu,
                    "source_model": model,
                    "source_curve": curve,
                    "profile_size": PROFILE_SIZE[profile],
                }
            )
            opt_idx += 1
    return pd.DataFrame(rows)


def serving_options_from_df(feasible_df) -> list[ServingOption]:
    options = []
    for _, row in feasible_df.iterrows():
        options.append(
            ServingOption(
                workload=str(row["workload"]),
                profile=str(row["profile"]),
                mu=float(row["mu"]),
                batch=int(row["batch"]),
                family=str(row["family"]),
                metrics={"source_model": row["source_model"], "source_curve": row["source_curve"]},
            )
        )
    return options


def current_workload_profile_counts(state: ClusterState | None) -> dict[tuple[str, str], int]:
    if state is None:
        return {}
    counts: dict[tuple[str, str], int] = {}
    for gpu in state.real_gpus():
        for inst in gpu.instances:
            if inst.profile in {"void", "unusable"} or inst.workload is None:
                continue
            key = (str(inst.workload), str(inst.profile))
            counts[key] = counts.get(key, 0) + 1
    return counts


def run_ours_target(
    *,
    scenario_id: str,
    demand: dict[str, float],
    feasible_df,
    prev_state: ClusterState | None,
    stage2_kwargs: dict[str, Any] | None = None,
    use_stage1_logical_delta: bool = True,
    apply_stage1_option_pruning: bool = False,
    stage2_use_prev_state: bool = True,
    stage1_continuity_objective: str = STAGE1_CONTINUITY_OBJECTIVE,
    stage1_prefer_fewest_slices: bool = STAGE1_PREFER_FEWEST_SLICES,
    stage1_workload_carryover_weights: dict[str, float] | None = None,
    conservative_3g_mu: bool = True,
    stage1_warm_start: bool = True,
) -> OursRound:
    arrival = [float(demand[workload]) for workload in WORKLOADS]
    stage1_start = time.perf_counter()
    logical_counts = (
        current_workload_profile_counts(prev_state)
        if use_stage1_logical_delta and prev_state is not None
        else None
    )
    # Same Stage 1 inputs as the k8s planner: 3g options use min(mu_3g, mu_4g)
    # and Gurobi starts from the current allocation.  Stage 2 keeps the raw mu.
    stage1_df = conservative_3g_option_dataframe(feasible_df) if conservative_3g_mu else feasible_df
    warm_start = (
        build_milp_warm_start_from_current_allocation(prev_state, feasible_df)
        if stage1_warm_start and prev_state is not None
        else None
    )
    milp = solve_milp_gurobi_batch_unified(
        stage1_df,
        arrival,
        n_workloads=len(WORKLOADS),
        verbose=False,
        apply_option_pruning=apply_stage1_option_pruning,
        current_workload_profile_counts=logical_counts,
        continuity_objective=stage1_continuity_objective,
        prefer_fewest_slices=stage1_prefer_fewest_slices,
        workload_carryover_weights=stage1_workload_carryover_weights,
        warm_start_res=warm_start,
    )
    milp["conservative3gMu"] = bool(conservative_3g_mu)
    stage1_sec = time.perf_counter() - stage1_start
    if not milp.get("feasible"):
        raise RuntimeError(f"ours MILP infeasible for {scenario_id}: {milp.get('status')}")
    if not milp.get("optimality_proven"):
        raise RuntimeError(f"ours Stage 1 not optimal for {scenario_id}: {milp.get('status')}")

    stage2_start = time.perf_counter()
    target_state = build_target_state_from_milp(
        milp,
        prev_state=prev_state if stage2_use_prev_state else None,
        feasible_option_df=feasible_df,
        workload_names=WORKLOADS,
        arrival_rate=arrival,
        verbose=False,
        **(stage2_kwargs or {}),
    )
    stage2_sec = time.perf_counter() - stage2_start
    stage2_metrics = dict(target_state.metadata.get("build_metrics", {}) or {})
    if not stage2_metrics.get("optimality_proven"):
        raise RuntimeError(
            f"ours Stage 2 not optimal for {scenario_id}: {stage2_metrics.get('solver_status')}"
        )
    result = cluster_state_to_allocation_result(
        method="ours",
        scenario_id=scenario_id,
        state=target_state,
        runtime_sec=stage1_sec + stage2_sec,
        stage_runtime_sec={"stage1_sec": stage1_sec, "stage2_sec": stage2_sec},
        metadata={
            "milp_status": milp.get("status"),
            "milp_gpu_count": milp.get("gpu_count"),
            "conservative_3g_mu": bool(conservative_3g_mu),
            "gurobi_threads": milp.get("gurobi_threads"),
            "gurobi_seed": milp.get("gurobi_seed"),
            "configured_mip_gap": milp.get("configured_mip_gap"),
            "stage2_gurobi_threads": stage2_metrics.get("gurobi_threads"),
            "stage2_gurobi_seed": stage2_metrics.get("gurobi_seed"),
            "stage2_configured_mip_gap": stage2_metrics.get("configured_mip_gap"),
        },
    )
    return OursRound(result=result, state=target_state, milp=milp, stage1_sec=stage1_sec, stage2_sec=stage2_sec)


def cluster_state_to_allocation_result(
    *,
    method: str,
    scenario_id: str,
    state: ClusterState,
    runtime_sec: float,
    stage_runtime_sec: dict[str, float],
    metadata: dict[str, Any],
) -> AllocationResult:
    gpus = []
    for gpu in sorted(state.real_gpus(), key=lambda item: int(item.gpu_id)):
        instances = []
        for inst in sorted(gpu.instances, key=lambda item: (item.start, item.end, item.profile)):
            if inst.profile in {"void", "unusable"} or inst.workload is None:
                continue
            instances.append(
                WorkloadInstance(
                    workload=str(inst.workload),
                    profile=str(inst.profile),
                    start=int(inst.start),
                    end=int(inst.end),
                    mu=float(inst.mu),
                    batch=int(inst.batch) if inst.batch is not None else None,
                )
            )
        if instances:
            gpus.append(GPUAllocation(gpu_id=int(gpu.gpu_id), instances=tuple(instances)))
    return AllocationResult(
        method=method,
        scenario_id=scenario_id,
        feasible=True,
        gpus=tuple(gpus),
        runtime_sec=float(runtime_sec),
        stage_runtime_sec=stage_runtime_sec,
        metadata=metadata,
    )


def allocation_to_gpus(allocation: AllocationResult | dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(allocation, AllocationResult):
        return allocation.to_dict()["gpus"]
    return list(allocation.get("gpus", []) or [])


def instance_records(allocation: AllocationResult | dict[str, Any]) -> list[dict[str, Any]]:
    records = []
    for gpu in allocation_to_gpus(allocation):
        gpu_id = int(gpu["gpu_id"])
        for inst in gpu.get("instances", []):
            workload = inst.get("workload")
            profile = inst.get("profile")
            if workload is None or profile in {"void", "unusable"}:
                continue
            records.append(
                {
                    "gpu_id": gpu_id,
                    "workload": str(workload),
                    "profile": str(profile),
                    "start": int(inst["start"]),
                    "end": int(inst["end"]),
                    "batch": int(inst["batch"]) if inst.get("batch") is not None else None,
                    "mu": float(inst.get("mu", 0.0)),
                }
            )
    return records


def allocation_similarity(source: AllocationResult, target: AllocationResult) -> dict[str, float]:
    source_records = instance_records(source)
    target_records = instance_records(target)
    target_count = len(target_records)
    if target_count == 0:
        return {
            "placement_similarity": 1.0,
            "partition_similarity": 1.0,
            "exact_workload_similarity": 1.0,
            "same_partition_only_similarity": 0.0,
            "instance_similarity": 1.0,
            "target_instances": 0,
            "preserved_placements": 0,
            "same_partitions": 0,
            "same_partition_workload_changed": 0,
        }

    source_partition = Counter(
        (r["gpu_id"], r["start"], r["end"], r["profile"])
        for r in source_records
    )
    target_partition = Counter(
        (r["gpu_id"], r["start"], r["end"], r["profile"])
        for r in target_records
    )
    same_partitions = sum((source_partition & target_partition).values())

    source_place = Counter(
        (r["gpu_id"], r["start"], r["end"], r["profile"], r["workload"])
        for r in source_records
    )
    target_place = Counter(
        (r["gpu_id"], r["start"], r["end"], r["profile"], r["workload"])
        for r in target_records
    )
    preserved = sum((source_place & target_place).values())

    source_inst = Counter((r["workload"], r["profile"]) for r in source_records)
    target_inst = Counter((r["workload"], r["profile"]) for r in target_records)
    inst_same = sum((source_inst & target_inst).values())
    partition_only = max(0, same_partitions - preserved)

    return {
        "placement_similarity": preserved / target_count,
        "partition_similarity": same_partitions / target_count,
        "exact_workload_similarity": preserved / target_count,
        "same_partition_only_similarity": partition_only / target_count,
        "instance_similarity": inst_same / target_count,
        "target_instances": target_count,
        "preserved_placements": preserved,
        "same_partitions": same_partitions,
        "same_partition_workload_changed": partition_only,
    }


def gpu_preservation(source: AllocationResult, target: AllocationResult) -> dict[str, float]:
    src = gpu_full_signatures(source, include_workload=True)
    tgt = gpu_full_signatures(target, include_workload=True)
    src_geom = gpu_full_signatures(source, include_workload=False)
    tgt_geom = gpu_full_signatures(target, include_workload=False)
    target_gpu_count = len(tgt)
    if target_gpu_count == 0:
        return {
            "target_gpu_count": 0,
            "same_gpu_geometry_count": 0,
            "same_gpu_exact_count": 0,
            "same_gpu_geometry_ratio": 1.0,
            "same_gpu_exact_ratio": 1.0,
        }
    same_geometry = sum(1 for gpu_id, sig in tgt_geom.items() if src_geom.get(gpu_id) == sig)
    same_exact = sum(1 for gpu_id, sig in tgt.items() if src.get(gpu_id) == sig)
    return {
        "target_gpu_count": int(target_gpu_count),
        "same_gpu_geometry_count": int(same_geometry),
        "same_gpu_exact_count": int(same_exact),
        "same_gpu_geometry_ratio": same_geometry / target_gpu_count,
        "same_gpu_exact_ratio": same_exact / target_gpu_count,
    }


def affinity_contribution_row(
    *,
    transition: str,
    change: str,
    current: AllocationResult,
    target_demand: dict[str, float],
    options: list[ServingOption],
    targets: dict[str, AllocationResult],
) -> dict[str, Any]:
    feasible_profiles = {(option.workload, option.profile) for option in options}
    current_records = instance_records(current)
    current_exact = Counter(record_exact_key(record) for record in current_records)
    feasible_current_exact = Counter(
        record_exact_key(record)
        for record in current_records
        if float(target_demand.get(str(record["workload"]), 0.0)) > 0.0
        and (str(record["workload"]), str(record["profile"])) in feasible_profiles
    )
    row: dict[str, Any] = {
        "transition": transition,
        "change": change,
        "current_placements": int(sum(current_exact.values())),
        "still_feasible_current_placements": int(sum(feasible_current_exact.values())),
    }
    for method, target in targets.items():
        target_exact = Counter(record_exact_key(record) for record in instance_records(target))
        retained = current_exact & target_exact
        feasible_retained = feasible_current_exact & target_exact
        row[f"{method}_retained_current_placements"] = int(sum(retained.values()))
        row[f"{method}_retained_feasible_current_placements"] = int(sum(feasible_retained.values()))
        row[f"{method}_unretained_feasible_current_placements"] = int(
            sum(feasible_current_exact.values()) - sum(feasible_retained.values())
        )
    return row


def record_exact_key(record: dict[str, Any]) -> tuple[int, int, int, str, str]:
    return (
        int(record["gpu_id"]),
        int(record["start"]),
        int(record["end"]),
        str(record["profile"]),
        str(record["workload"]),
    )


def gpu_full_signatures(allocation: AllocationResult, *, include_workload: bool) -> dict[int, tuple[tuple[Any, ...], ...]]:
    out = {}
    for gpu in allocation_to_gpus(allocation):
        entries = []
        for inst in gpu.get("instances", []):
            if inst.get("profile") in {"void", "unusable"} or inst.get("workload") is None:
                continue
            base = (int(inst["start"]), int(inst["end"]), str(inst["profile"]))
            if include_workload:
                base = (*base, str(inst["workload"]))
            entries.append(base)
        if entries:
            out[int(gpu["gpu_id"])] = tuple(sorted(entries))
    return out


def service_rate_coverage(allocation: AllocationResult, demand: dict[str, float]) -> tuple[float, dict[str, float]]:
    covered = covered_throughput(allocation.gpus)
    ratios = {}
    for workload in WORKLOADS:
        required = float(demand.get(workload, 0.0))
        if required <= 0:
            continue
        ratios[workload] = float(covered.get(workload, 0.0)) / required
    return (min(ratios.values()) if ratios else 1.0), ratios


def paper_action_counts(method: str, actions: list[dict[str, Any]]) -> dict[str, int]:
    if method == "ours":
        return slicewise_paper_action_counts(actions)
    if method == "jormungandr":
        return jormungandr_paper_action_counts(actions)
    raise ValueError(f"Unsupported method for action counting: {method}")


def transition_gpu_overhead_counts(
    current: AllocationResult,
    target: AllocationResult,
    transition_plan: dict[str, Any] | None,
) -> dict[str, int]:
    current_gpu_count = int(current.gpu_count)
    target_gpu_count = int(target.gpu_count)
    base_gpu_count = max(current_gpu_count, target_gpu_count)
    raw_peak = (transition_plan or {}).get("peak_active_gpu", base_gpu_count)
    peak_active_gpu = max(base_gpu_count, int(raw_peak or base_gpu_count))
    return {
        "current_gpu_count": current_gpu_count,
        "target_gpu_count": target_gpu_count,
        "base_gpu_count": base_gpu_count,
        "peak_active_gpu": peak_active_gpu,
        "extra_gpu": max(0, peak_active_gpu - base_gpu_count),
    }


def slicewise_paper_action_counts(actions: list[dict[str, Any]]) -> dict[str, int]:
    create_spec_by_root: dict[str, int] = {}
    delete_slots_by_root: dict[str, int] = {}
    for action in actions:
        root = str(action.get("abstractRoot") or "")
        if not root:
            continue
        if action.get("type") == "configure_full_template":
            create_spec_by_root[root] = count_create_spec_slots(action.get("createSpec"))
        elif action.get("type") == "delete_instance":
            delete_slots_by_root[root] = delete_slots_by_root.get(root, 0) + count_action_slots(action)

    pod_creates = 0
    pod_deletes = 0
    mig_creates = 0
    mig_deletes = 0
    batch_roots: set[str] = set()
    bridge_workload_roots: set[str] = set()
    for action in actions:
        action_type = str(action.get("type"))
        root = str(action.get("abstractRoot") or "")
        transition_mode = str(action.get("transitionMode") or "")
        if transition_mode == "bridge_workload_replacement" and root:
            bridge_workload_roots.add(root)
        if action_type == "configure_full_template":
            mig_creates += count_create_spec_slots(action.get("createSpec"))
            if transition_mode == "in_place_reconfiguration":
                mig_deletes += delete_slots_by_root.get(root, 0)
        elif action_type == "configure_partial_profile":
            mig_creates += count_action_field_slots(action, "createSlots")
            mig_deletes += count_action_field_slots(action, "deleteSlots")
        elif action_type == "clear_template":
            mig_deletes += count_template_profiles(action.get("template"))
        elif action_type == "place_instance":
            pod_creates += 1
        elif action_type == "delete_instance":
            pod_deletes += 1
        elif action_type in {"patch_batch_config", "apply_batch", "verify_batch", "update_batch"}:
            root = str(action.get("abstractRoot") or action.get("id") or "")
            if root:
                batch_roots.add(root)

    total = pod_creates + pod_deletes + mig_creates + mig_deletes
    return {
        "created_pods": int(pod_creates),
        "deleted_pods": int(pod_deletes),
        "created_mig_instances": int(mig_creates),
        "deleted_mig_instances": int(mig_deletes),
        "created_instances": int(pod_creates),
        "deleted_instances": int(pod_deletes),
        "reconfigured_gpus": int(mig_creates + mig_deletes),
        "instance_create": int(pod_creates),
        "instance_delete": int(pod_deletes),
        "configuration_change": int(mig_creates + mig_deletes),
        "batch_change": len(batch_roots),
        "bridge_workload_replacement": len(bridge_workload_roots),
        "total_abstract_actions": int(total),
    }


def jormungandr_paper_action_counts(actions: list[dict[str, Any]]) -> dict[str, int]:
    pod_creates = 0
    pod_deletes = 0
    mig_creates = 0
    mig_deletes = 0
    for action in actions:
        action_type = str(action.get("type"))
        if action_type == "create_container":
            pod_creates += 1
        elif action_type == "delete_container":
            pod_deletes += 1
        elif action_type == "migrate_container":
            pod_creates += 1
            pod_deletes += 1
        elif action_type == "create_mig_instance":
            mig_creates += 1
        elif action_type == "delete_mig_instance":
            mig_deletes += 1
        elif action_type == "repartition_gpu":
            if "create_instances" in action or "delete_instances" in action:
                mig_creates += count_action_instances(action, "create_instances")
                mig_deletes += count_action_instances(action, "delete_instances")
            else:
                mig_creates += count_profiles(action.get("profiles"))
                mig_deletes += count_profiles(action.get("old_profiles"))

    total = pod_creates + pod_deletes + mig_creates + mig_deletes
    return {
        "created_pods": int(pod_creates),
        "deleted_pods": int(pod_deletes),
        "created_mig_instances": int(mig_creates),
        "deleted_mig_instances": int(mig_deletes),
        "created_instances": int(pod_creates),
        "deleted_instances": int(pod_deletes),
        "reconfigured_gpus": int(mig_creates + mig_deletes),
        "instance_create": int(pod_creates),
        "instance_delete": int(pod_deletes),
        "configuration_change": int(mig_creates + mig_deletes),
        "batch_change": 0,
        "bridge_workload_replacement": 0,
        "total_abstract_actions": int(total),
    }


def count_action_slots(action: dict[str, Any]) -> int:
    raw_slots = action.get("slots")
    if raw_slots is None and action.get("slot") is not None:
        raw_slots = [action.get("slot")]
    if not raw_slots:
        return 0
    return len([slot for slot in raw_slots if isinstance(slot, (list, tuple)) and len(slot) >= 3])


def count_create_spec_slots(spec: Any) -> int:
    if not isinstance(spec, str) or not spec:
        return 0
    return len([part for part in re.split(r"\s*,\s*", spec.strip()) if part])


def count_template_profiles(template: Any) -> int:
    if not isinstance(template, str) or not template:
        return 0
    raw = template.strip()
    if not raw:
        return 0
    if ":" in raw:
        return count_create_spec_slots(raw)
    return len([part for part in re.split(r"\s*\+\s*", raw) if part and part not in {"0", "void", "unusable"}])


def count_profiles(profiles: Any) -> int:
    if not isinstance(profiles, list):
        return 0
    return len([profile for profile in profiles if str(profile) not in {"", "void", "unusable"}])


def count_action_instances(action: dict[str, Any], field: str) -> int:
    raw_instances = action.get(field)
    if not isinstance(raw_instances, list):
        return 0
    return len([inst for inst in raw_instances if isinstance(inst, dict)])


def count_action_field_slots(action: dict[str, Any], field: str) -> int:
    raw_slots = action.get(field)
    if not raw_slots:
        return 0
    return len([slot for slot in raw_slots if isinstance(slot, (list, tuple)) and len(slot) >= 3])


def gpu_geometries(allocation: AllocationResult) -> dict[int, tuple[tuple[int, int, str], ...]]:
    out = {}
    for gpu in allocation_to_gpus(allocation):
        instances = tuple(
            sorted(
                (int(inst["start"]), int(inst["end"]), str(inst["profile"]))
                for inst in gpu.get("instances", [])
                if inst.get("profile") not in {"void", "unusable"}
            )
        )
        out[int(gpu["gpu_id"])] = instances
    return out


def summarize_milp(milp: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": milp.get("status"),
        "gpu_count": milp.get("gpu_count"),
        "total_instances": milp.get("total_instances"),
        "elapsed": milp.get("elapsed"),
        "K_total": milp.get("K_total"),
    }


def write_catalog(feasible_df) -> None:
    feasible_df.to_csv(RESULT_ROOT / "serving_catalog.csv", index=False)


def write_scenario_table() -> None:
    rows = []
    for transition_id, change, source_key, target_key in TRANSITIONS:
        src = demand_for(source_key)
        tgt = demand_for(target_key)
        for vector, demand in [("Source", src), ("Target", tgt)]:
            row = {"transition": transition_id, "change": change, "vector": vector}
            row.update(demand)
            rows.append(row)
    write_csv(RESULT_ROOT / "controlled_scenarios.csv", rows)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def plot_all(
    summary_rows: list[dict[str, Any]],
    action_rows: list[dict[str, Any]],
    service_rows: list[dict[str, Any]],
    gpu_preservation_rows: list[dict[str, Any]],
    runtime_rows: list[dict[str, Any]],
    transition_gpu_rows: list[dict[str, Any]] | None = None,
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib-cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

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
    colors = {
        "ours": "#EF767A",
        "affinity_first_parvagpu": "#F2B134",
        "parvagpu_mig": "#48C0AA",
        "jormungandr": "#456990",
    }
    labels = {
        "ours": "SliceWise",
        "affinity_first_parvagpu": "Affinity",
        "parvagpu_mig": "Parva",
        "jormungandr": "Jorm.",
    }
    compact_labels = {
        "ours": "SliceWise",
        "affinity_first_parvagpu": "Affinity",
        "parvagpu_mig": "Parva",
        "jormungandr": "Jorm.",
    }
    summary = pd.DataFrame(summary_rows)
    actions = pd.DataFrame(action_rows)
    runtime = pd.DataFrame(runtime_rows)
    transition_gpu = pd.DataFrame(transition_gpu_rows or [])
    order = [f"T{i}" for i in range(10)]

    compact_grouped_bar(
        summary,
        order=order,
        value="gpu_count",
        methods=["ours", "affinity_first_parvagpu", "parvagpu_mig", "jormungandr"],
        colors=colors,
        labels=compact_labels,
        ylabel="GPU count",
        path=FIGURE_ROOT / "plan_quality_gpu_count",
        ylim=None,
        yticks=[0, 10, 20, 30, 40, 50],
    )
    compact_grouped_bar(
        summary,
        order=order,
        value="partition_similarity",
        methods=["ours", "affinity_first_parvagpu", "parvagpu_mig", "jormungandr"],
        colors=colors,
        labels=compact_labels,
        ylabel="MIG placement\npreservation rate",
        path=FIGURE_ROOT / "plan_quality_partition_same_rate",
        percent_axis=True,
        fig_height=1.72,
    )
    compact_grouped_bar(
        summary,
        order=order,
        value="exact_workload_similarity",
        methods=["ours", "affinity_first_parvagpu", "parvagpu_mig", "jormungandr"],
        colors=colors,
        labels=compact_labels,
        ylabel="Workload placement\npreservation rate",
        path=FIGURE_ROOT / "plan_quality_exact_same_rate",
        percent_axis=True,
        fig_height=1.72,
    )
    compact_grouped_bar(
        summary,
        order=order,
        value="whole_gpu_preservation",
        methods=["ours", "affinity_first_parvagpu", "parvagpu_mig", "jormungandr"],
        colors=colors,
        labels=compact_labels,
        ylabel="Whole-GPU\npreservation rate",
        path=FIGURE_ROOT / "plan_quality_whole_gpu_preservation_rate",
        percent_axis=True,
        fig_height=1.72,
    )
    preservation_overlay_bar(
        summary,
        order=order,
        methods=["ours", "affinity_first_parvagpu", "parvagpu_mig", "jormungandr"],
        colors=colors,
        labels=compact_labels,
        path=FIGURE_ROOT / "plan_quality_preservation_rates",
    )
    stacked_action_bar(
        actions,
        order=order,
        methods=["ours", "jormungandr"],
        labels=labels,
        ylabel="Transition operations",
        path=FIGURE_ROOT / "plan_quality_transition_actions",
    )
    if not transition_gpu.empty:
        compact_grouped_bar(
            transition_gpu,
            order=order,
            value="extra_gpu",
            methods=["ours", "jormungandr"],
            colors=colors,
            labels=compact_labels,
            ylabel="Extra GPUs",
            path=FIGURE_ROOT / "plan_quality_transition_extra_gpu",
            ylim=None,
        )
    runtime_bar(
        runtime,
        scope="target_allocation",
        order=order,
        methods=["ours", "affinity_first_parvagpu", "parvagpu_mig", "jormungandr"],
        colors=colors,
        labels=compact_labels,
        ylabel="log10(ms)",
        path=FIGURE_ROOT / "plan_quality_target_runtime",
    )
    runtime_bar(
        runtime,
        scope="transition_plan",
        order=order,
        methods=["ours", "jormungandr"],
        colors=colors,
        labels=compact_labels,
        ylabel="log10(ms)",
        path=FIGURE_ROOT / "plan_quality_transition_runtime",
    )


TARGET_YTICK_SPACING_IN = 3.6 / 25.4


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


def save_fig(fig: Any, path: Path, preserve_spacing: bool = False) -> None:
    import matplotlib.pyplot as plt

    if fig.axes and not preserve_spacing:
        match_y_tick_spacing(fig, fig.axes[0])
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=FIGURE_PAD_IN)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", pad_inches=FIGURE_PAD_IN, dpi=FIGURE_DPI)
    plt.close(fig)


def vertical_label(text: str, path: Path) -> None:
    import matplotlib.pyplot as plt

    # Fixed canvas keeps width-based LaTeX inclusion from over-scaling the label.
    fig = plt.figure(figsize=(0.21, 2.38))
    fig.text(0.5, 0.5, text, rotation=90, ha="center", va="center", fontsize=8)
    save_fig(fig, path)


def grouped_bar(
    df,
    *,
    order: list[str],
    value: str,
    methods: list[str],
    colors: dict[str, str],
    labels: dict[str, str],
    ylabel: str,
    path: Path,
    ylim: tuple[float, float] | None = None,
    horizontal_line: float | None = None,
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    pivot = df.pivot(index="transition", columns="method", values=value).reindex(order)
    x = np.arange(len(order))
    width = 0.78 / len(methods)
    fig, ax = plt.subplots(figsize=(DOUBLE_COL_WIDTH_IN, 2.05))
    for idx, method in enumerate(methods):
        offset = (idx - (len(methods) - 1) / 2) * width
        ax.bar(
            x + offset,
            pivot[method].to_numpy(dtype=float),
            width=width,
            label=labels[method],
            color=colors[method],
            edgecolor="black",
            linewidth=0.35,
        )
    if horizontal_line is not None:
        ax.axhline(horizontal_line, color="#444444", linewidth=0.8, linestyle="--")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.grid(axis="y", color="#D9DEE8", linewidth=0.6)
    ax.set_axisbelow(True)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.legend(ncol=len(methods), loc="upper center", bbox_to_anchor=(0.5, 1.20), frameon=False, fontsize=7.8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout(pad=0.20)
    save_fig(fig, path)


def compact_grouped_bar(
    df,
    *,
    order: list[str],
    value: str,
    methods: list[str],
    colors: dict[str, str],
    labels: dict[str, str],
    ylabel: str,
    path: Path,
    ylim: tuple[float, float] | None = (0, 1.20),
    percent_axis: bool = False,
    yticks: list[float] | None = None,
    fig_height: float = 1.70,
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import PercentFormatter

    pivot = df.pivot(index="transition", columns="method", values=value).reindex(order)
    center_step = 1.3
    x = np.arange(len(order)) * center_step
    width = min(0.30, 0.92 / max(1, len(methods)))
    fig_width = SIDE_LEGEND_WIDTH_IN if len(methods) <= 3 else SIDE_LEGEND_WIDE_WIDTH_IN
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    for idx, method in enumerate(methods):
        offset = (idx - (len(methods) - 1) / 2) * width
        ax.bar(
            x + offset,
            pivot[method].to_numpy(dtype=float),
            width=width,
            label=labels[method],
            color=colors[method],
            edgecolor="black",
            linewidth=0.3,
        )

    ax.set_ylabel(ylabel, labelpad=2)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    if ylim is None:
        ymax = float(np.nanmax(pivot.to_numpy(dtype=float)))
        ax.set_ylim(0, ymax * 1.20 if ymax > 0 else 1.0)
    else:
        ax.set_ylim(*ylim)
        ax.set_yticks(np.linspace(0.0, 1.0, 6))
    if yticks is not None:
        ax.set_yticks(yticks)
    if percent_axis:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.grid(axis="y", color="#D9DEE8", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.legend(
        ncol=len(methods),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        frameon=False,
        borderaxespad=0.0,
        handlelength=1.2,
        handletextpad=0.40,
        columnspacing=0.80,
        labelspacing=0.25,
        fontsize=7.8,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.18, top=0.90)
    save_fig(fig, path)


def preservation_overlay_bar(
    df,
    *,
    order: list[str],
    methods: list[str],
    colors: dict[str, str],
    labels: dict[str, str],
    path: Path,
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

    plt.rcParams["hatch.linewidth"] = 0.35
    metrics = [
        ("partition_similarity", "MIG placement", None),
        ("exact_workload_similarity", "Workload placement", "//////"),
        ("whole_gpu_preservation", "Whole-GPU", "\\\\\\\\\\\\"),
    ]
    pivots = {
        value: df.pivot(index="transition", columns="method", values=value).reindex(order)
        for value, _, _ in metrics
    }
    center_step = 1.3
    x = np.arange(len(order)) * center_step
    width = min(0.30, 0.92 / max(1, len(methods)))
    fig, ax = plt.subplots(figsize=(SIDE_LEGEND_WIDE_WIDTH_IN, 2.18))

    for idx, method in enumerate(methods):
        offset = (idx - (len(methods) - 1) / 2) * width
        positions = x + offset
        mig_values = pivots["partition_similarity"][method].to_numpy(dtype=float)
        ax.bar(
            positions,
            mig_values,
            width=width,
            color=colors[method],
            edgecolor="black",
            linewidth=0.3,
            zorder=2,
        )
        workload_values = pivots["exact_workload_similarity"][method].to_numpy(dtype=float)
        gpu_values = pivots["whole_gpu_preservation"][method].to_numpy(dtype=float)
        ax.bar(
            positions,
            gpu_values,
            width=width,
            facecolor="none",
            edgecolor="black",
            linewidth=0.35,
            hatch="\\\\\\\\\\\\",
            zorder=3,
        )
        ax.bar(
            positions,
            workload_values,
            width=width,
            facecolor="none",
            edgecolor="black",
            linewidth=0.35,
            hatch="//////",
            zorder=4,
        )

    ax.set_ylabel("Preservation\nrate", labelpad=3)
    ax.yaxis.label.set_size(7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.tick_params(axis="both", labelsize=7.8)
    ax.set_ylim(0, 1.20)
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.grid(axis="y", color="#D9DEE8", linewidth=0.55)
    ax.set_axisbelow(True)

    method_handles = [
        Patch(facecolor=colors[method], edgecolor="black", linewidth=0.3, label=labels[method])
        for method in methods
    ]
    metric_handles = [
        Patch(facecolor="white", edgecolor="black", linewidth=0.3, label="MIG placement"),
        Patch(facecolor="white", edgecolor="black", hatch="//////", linewidth=0.35, label="Workload placement"),
        Patch(facecolor="white", edgecolor="black", hatch="\\\\\\\\\\\\", linewidth=0.35, label="Whole-GPU"),
    ]
    method_legend = fig.legend(
        handles=method_handles,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.57, 0.99),
        frameon=False,
        borderaxespad=0.0,
        handlelength=1.2,
        handletextpad=0.40,
        columnspacing=0.80,
        labelspacing=0.35,
        fontsize=7.3,
    )
    fig.add_artist(method_legend)
    fig.legend(
        handles=metric_handles,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.57, 0.87),
        frameon=False,
        borderaxespad=0.0,
        handlelength=1.2,
        handletextpad=0.40,
        columnspacing=0.80,
        labelspacing=0.35,
        fontsize=7.3,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.14, top=0.68)
    match_y_tick_spacing(fig, ax)
    save_fig(fig, path, preserve_spacing=True)


def runtime_bar(
    df,
    *,
    scope: str,
    order: list[str],
    methods: list[str],
    colors: dict[str, str],
    labels: dict[str, str],
    ylabel: str,
    path: Path,
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    subset = df[df["scope"] == scope].copy()
    if subset.empty:
        return
    pivot = subset.pivot(index="transition", columns="method", values="runtime_ms").reindex(order)
    log_pivot = pivot.map(lambda value: math.log10(float(value)) if float(value) > 0 else float("nan"))
    center_step = 1.3
    x = np.arange(len(order)) * center_step
    width = min(0.30, 0.92 / max(1, len(methods)))
    fig_width = SINGLE_COL_WIDTH_IN if len(methods) <= 3 else SIDE_LEGEND_WIDTH_IN
    fig, ax = plt.subplots(figsize=(fig_width, 1.70))
    for idx, method in enumerate(methods):
        offset = (idx - (len(methods) - 1) / 2) * width
        ax.bar(
            x + offset,
            log_pivot[method].to_numpy(dtype=float),
            width=width,
            label=labels[method],
            color=colors[method],
            edgecolor="black",
            linewidth=0.3,
        )

    positive = log_pivot[methods].to_numpy(dtype=float)
    positive = positive[np.isfinite(positive)]
    ymin = 0
    ymax_tick = int(np.ceil(float(np.max(positive))))
    ax.set_ylim(ymin, max(6, ymax_tick + 0.35))
    ticks = list(range(ymin, ymax_tick + 1))
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(tick) for tick in ticks])

    ax.set_ylabel(ylabel, labelpad=2)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.grid(axis="y", color="#D9DEE8", linewidth=0.55, which="major")
    ax.set_axisbelow(True)
    ax.legend(
        ncol=len(methods),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        frameon=False,
        borderaxespad=0.0,
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=0.8,
        labelspacing=0.25,
        fontsize=7.8,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.17, top=0.89)
    save_fig(fig, path)


def stacked_action_bar(
    df,
    *,
    order: list[str],
    methods: list[str],
    labels: dict[str, str],
    ylabel: str,
    path: Path,
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    action_edge_width = 0.3
    plt.rcParams["hatch.linewidth"] = action_edge_width

    components = [
        ("created_pods", "Create pod", "#66BC98"),
        ("deleted_pods", "Delete pod", "#AAD09D"),
        ("created_mig_instances", "Create MIG", "#E3EA96"),
        ("deleted_mig_instances", "Delete MIG", "#FCDCB9"),
    ]
    df = df.copy()
    for column, _, _ in components:
        df[column] = df[column].astype(float)
    hatches = {"ours": "", "jormungandr": "//////"}
    center_step = 1.3 if len(methods) == 3 else 1.0
    x = np.arange(len(order)) * center_step
    width = 0.30
    fig, ax = plt.subplots(figsize=(SIDE_LEGEND_WIDE_WIDTH_IN, 1.95))
    for idx, method in enumerate(methods):
        method_df = df[df["method"] == method].set_index("transition").reindex(order)
        offset = (idx - (len(methods) - 1) / 2) * width
        bottom = np.zeros(len(order), dtype=float)
        for value, component_label, color in components:
            values = method_df[value].to_numpy(dtype=float)
            ax.bar(
                x + offset,
                values,
                width=width,
                bottom=bottom,
                color=color,
                edgecolor="black",
                linewidth=action_edge_width,
                hatch=hatches.get(method, ""),
                label=component_label if idx == 0 else None,
            )
            bottom += values

    ax.set_ylabel(ylabel, labelpad=2)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    max_total = float(
        df[df["method"].isin(methods)][
            ["created_pods", "deleted_pods", "created_mig_instances", "deleted_mig_instances"]
        ]
        .sum(axis=1)
        .max()
    )
    upper_tick = int(np.ceil(max_total / 200.0) * 200)
    ax.set_ylim(0, upper_tick + 100)
    ax.set_yticks(list(range(0, upper_tick, 200)))
    ax.grid(axis="y", color="#D9DEE8", linewidth=0.55)
    ax.set_axisbelow(True)
    component_handles = [
        Patch(facecolor=color, edgecolor="black", linewidth=action_edge_width, label=component_label)
        for _, component_label, color in components
    ]
    method_handles = [
        Patch(facecolor="#F9FAFB", edgecolor="black", linewidth=action_edge_width, hatch=hatches.get(method, ""), label=labels[method])
        for method in methods
    ]
    fig.legend(
        handles=[*component_handles, *method_handles],
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.80),
        frameon=False,
        borderaxespad=0.0,
        handlelength=1.05,
        handletextpad=0.30,
        columnspacing=0.75,
        labelspacing=0.16,
        fontsize=7.8,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.15, top=0.70)
    save_fig(fig, path)


def format_runtime_tick(value: float) -> str:
    if value >= 1000:
        return f"{int(value / 1000)}k"
    return str(int(value))


def lighten_color(color: str, amount: float = 0.55) -> str:
    import matplotlib.colors as mcolors

    rgb = mcolors.to_rgb(color)
    light = tuple(channel + (1.0 - channel) * amount for channel in rgb)
    return mcolors.to_hex(light)


def stacked_similarity_bar(
    df,
    *,
    order: list[str],
    methods: list[str],
    colors: dict[str, str],
    labels: dict[str, str],
    ylabel: str,
    path: Path,
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    exact = (
        df.pivot(index="transition", columns="method", values="exact_workload_similarity")
        .reindex(order)
        .fillna(0.0)
    )
    partition_only = (
        df.pivot(index="transition", columns="method", values="same_partition_only_similarity")
        .reindex(order)
        .fillna(0.0)
    )
    x = np.arange(len(order))
    width = 0.78 / len(methods)
    fig, ax = plt.subplots(figsize=(DOUBLE_COL_WIDTH_IN, 2.35))

    for idx, method in enumerate(methods):
        offset = (idx - (len(methods) - 1) / 2) * width
        light = lighten_color(colors[method], 0.58)
        ax.bar(
            x + offset,
            partition_only[method].to_numpy(dtype=float),
            width=width,
            color=light,
            edgecolor="black",
            linewidth=0.35,
        )
        ax.bar(
            x + offset,
            exact[method].to_numpy(dtype=float),
            bottom=partition_only[method].to_numpy(dtype=float),
            width=width,
            color=colors[method],
            edgecolor="black",
            linewidth=0.35,
        )

    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", color="#D9DEE8", linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    method_handles = [
        Patch(facecolor=colors[method], edgecolor="black", linewidth=0.35, label=labels[method])
        for method in methods
    ]
    shade_handles = [
        Patch(facecolor="#9CA3AF", edgecolor="black", linewidth=0.35, label="same partition + workload"),
        Patch(facecolor=lighten_color("#9CA3AF", 0.58), edgecolor="black", linewidth=0.35, label="same partition only"),
    ]
    fig.legend(
        handles=method_handles,
        ncol=len(methods),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        frameon=False,
        fontsize=7.8,
    )
    fig.legend(
        handles=shade_handles,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.88),
        frameon=False,
        fontsize=7.8,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.74), pad=0.20)
    save_fig(fig, path)


if __name__ == "__main__":
    main()

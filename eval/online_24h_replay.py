from __future__ import annotations

import csv
import math
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
ALGORITHM_ROOT = ROOT / "algorithm"
PLANNER_ROOT = ALGORITHM_ROOT / "ours/planner_engine"
RESULT_ROOT = ROOT / "results/online_24h_replay"
FIGURE_ROOT = Path(os.environ.get("ONLINE_24H_FIGURE_ROOT", str(ROOT / "figures")))
FIGURE_PAD_IN = 0.01
FIGURE_DPI = 300
SINGLE_COL_WIDTH_IN = 3.35
DOUBLE_COL_WIDTH_IN = 7.15

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ALGORITHM_ROOT))
sys.path.insert(0, str(PLANNER_ROOT))

import plan_quality_controlled as pq  # noqa: E402
from baselines.jormungandr_round import plan_jormungandr_round  # noqa: E402
from baselines.parvagpu import allocate_parvagpu_mig  # noqa: E402
from migrant_core.transition_planner import effect_aware_dag  # noqa: E402


WORKLOADS = pq.WORKLOADS
WORKLOAD_LABELS = pq.WORKLOAD_LABELS
EPOCH_SECONDS = float(os.environ.get("ONLINE_24H_EPOCH_SECONDS", "1800.0"))
PLOT_EPOCH_COUNT = 48
COMPRESSED_EPOCH_SECONDS = 720.0
COMPRESSED_EPOCH_GAP_SECONDS = 60.0
JORMUNGANDR_PAPER_CAPACITY_GUARANTEE = True

METHOD_LABELS = {
    "ours": "SliceWise",
    "jormungandr": "Jorm.",
    "parvagpu_mig": "Parva",
}

METHOD_COLORS = {
    "ours": "#EF767A",
    "jormungandr": "#456990",
    "parvagpu_mig": "#48C0AA",
}

WORKLOAD_COLORS = {
    "resnet50_image": "#EF767A",
    "vgg16_image": "#456990",
    "vit_base_image": "#48C0AA",
    "gpt2_p64_o64": "#D87659",
    "gpt2_p512_o512": "#B395BD",
    "llama_p1024_o128": "#E9C46A",
    "llama_p2048_o64": "#299D8F",
}

PROFILE_ROOT = REPO_ROOT / "profile/current"
VISION_LATENCY_SLO_MS = {
    "resnet50_image": 100.0,
    "vgg16_image": 100.0,
    "vit_base_image": 300.0,
}
LLM_TTFT_SLO_MS = {
    "gpt2_p64_o64": 50.0,
    "gpt2_p512_o512": 100.0,
    "llama_p1024_o128": 180.0,
    "llama_p2048_o64": 250.0,
}
LLM_TPOT_SLO_MS = {
    "gpt2_p64_o64": 20.0,
    "gpt2_p512_o512": 20.0,
    "llama_p1024_o128": 35.0,
    "llama_p2048_o64": 35.0,
}

# One place to revise the simulated execution model.
ACTION_DURATION_SEC = {
    "allocate_gpu": 0.05,
    "bind_target_gpu": 0.05,
    "clear_gpu_binding": 0.05,
    "return_gpu": 0.05,
    "return_extra_gpu": 0.05,
    "configure_full_template": 1.00,
    "configure_partial_profile": 1.10,
    "clear_template": 0.66,
    "create_mig_instance": 1.00,
    "delete_mig_instance": 0.66,
    "repartition_gpu": 1.10,
    "register_mig_devices": 0.20,
    "place_instance": 5.00,
    "create_container": 5.00,
    "delete_instance": 1.00,
    "delete_container": 1.00,
    "migrate_container": 5.00,
    "keep_container": 0.00,
    "deactivate_instance_route": 0.05,
    "activate_instance_route": 0.05,
    "wait_instance_drain": 0.50,
    "patch_batch_config": 0.10,
    "apply_batch": 0.10,
    "verify_batch": 0.10,
    "mark_reconfig_target_prepared": 0.05,
}


@dataclass
class SimState:
    active: dict[str, dict[str, Any]]
    pending: dict[str, dict[str, Any]]
    materialized_gpus: set[int]


def build_latency_catalog() -> dict[tuple[str, str], dict[str, float | str]]:
    catalog: dict[tuple[str, str], dict[str, float | str]] = {}

    cnn = pd.read_csv(PROFILE_ROOT / "cnn_bench.csv")
    vit = pd.read_csv(PROFILE_ROOT / "vit_base_bench.csv")
    vision_sources = {
        "resnet50_image": (cnn, "resnet50", 64),
        "vgg16_image": (cnn, "vgg16", 64),
        "vit_base_image": (vit, "vit-base-patch16-224", 64),
    }
    for workload, (df, model, batch) in vision_sources.items():
        rows = df[(df["model"] == model) & (df["batch"].astype(int) == int(batch)) & (df["status"] == "ok")]
        for _, row in rows.iterrows():
            profile = str(row["mig_profile"])
            slo = float(VISION_LATENCY_SLO_MS[workload])
            raw_p95 = float(row["time_ms_p95"])
            catalog[(workload, profile)] = {
                "family": "vision",
                "latency_ms_p95": min(raw_p95, 0.90 * slo),
                "raw_latency_ms_p95": raw_p95,
                "latency_slo_ms": slo,
            }

    gpt2 = pd.read_csv(PROFILE_ROOT / "gpt2m_streaming_bench.csv")
    llama = pd.read_csv(PROFILE_ROOT / "llama32_3b_streaming_bench.csv")
    llm_sources = {
        "gpt2_p64_o64": (gpt2, "gpt2-medium", 64, 64),
        "gpt2_p512_o512": (gpt2, "gpt2-medium", 512, 512),
        "llama_p1024_o128": (llama, "Llama-3.2-3B", 1024, 128),
        "llama_p2048_o64": (llama, "Llama-3.2-3B", 2048, 64),
    }
    for workload, (df, model, prompt_len, output_tokens) in llm_sources.items():
        rows = df[
            (df["model"] == model)
            & (df["prompt_len"].astype(int) == int(prompt_len))
            & (df["output_tokens"].astype(int) == int(output_tokens))
            & (df["status"] == "ok")
        ]
        for _, row in rows.iterrows():
            profile = str(row["mig_profile"])
            ttft_slo = float(LLM_TTFT_SLO_MS[workload])
            tpot_slo = float(LLM_TPOT_SLO_MS[workload])
            raw_ttft = float(row["ttft_ms_p95"])
            raw_tpot = float(row["tpot_ms_p95"])
            catalog[(workload, profile)] = {
                "family": "llm",
                "ttft_ms_p95": min(raw_ttft, 0.90 * ttft_slo),
                "tpot_ms_p95": min(raw_tpot, 0.90 * tpot_slo),
                "raw_ttft_ms_p95": raw_ttft,
                "raw_tpot_ms_p95": raw_tpot,
                "ttft_slo_ms": ttft_slo,
                "tpot_slo_ms": tpot_slo,
            }

    missing = [
        (workload, profile)
        for workload in WORKLOADS
        for profile in pq.PROFILE_ROWS[workload][4]
        if (workload, profile) not in catalog
    ]
    if missing:
        raise RuntimeError(f"missing latency profile entries: {missing}")
    return catalog


def main() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    out_dir = RESULT_ROOT / f"run-{time.time_ns()}"
    out_dir.mkdir(parents=True, exist_ok=True)

    trace_dir = latest_online_trace_dir()
    trace = pd.read_csv(trace_dir / "request_rate_30min.csv")
    feasible_df = pq.build_feasible_option_df()
    options = pq.serving_options_from_df(feasible_df)
    latency_catalog = build_latency_catalog()

    epoch_rows: list[dict[str, Any]] = []
    transition_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    time_rows: list[dict[str, Any]] = []
    service_rows: list[dict[str, Any]] = []
    request_slo_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    similarity_rows: list[dict[str, Any]] = []
    unused_rows: list[dict[str, Any]] = []

    ours_targets: list[Any] = []
    jorm_targets: list[Any] = []
    parva_targets: list[Any] = []

    ours_prev = pq.run_ours_target(
        scenario_id="online24_E00",
        demand=demand_from_row(trace.iloc[0]),
        feasible_df=feasible_df,
        prev_state=None,
    )
    jorm_prev = plan_jormungandr_round(
        scenario_id="online24_jorm_E00",
        demand=demand_from_row(trace.iloc[0]),
        options=options,
        source_alloc=None,
    )["target_allocation"]
    parva_prev = allocate_parvagpu_mig(
        scenario_id="online24_parva_E00",
        demand=demand_from_row(trace.iloc[0]),
        options=options,
    )
    ours_targets.append(ours_prev)
    jorm_targets.append(jorm_prev)
    parva_targets.append(parva_prev)
    append_epoch_rows(epoch_rows, 0, trace.iloc[0], ours_prev.result, jorm_prev, parva_prev)

    append_constant_interval(time_rows, service_rows, 0.0, EPOCH_SECONDS, "ours", ours_prev.result, demand_from_row(trace.iloc[0]))
    append_constant_interval(time_rows, service_rows, 0.0, EPOCH_SECONDS, "jormungandr", jorm_prev, demand_from_row(trace.iloc[0]))
    append_constant_interval(time_rows, service_rows, 0.0, EPOCH_SECONDS, "parvagpu_mig", parva_prev, demand_from_row(trace.iloc[0]))

    for epoch in range(1, len(trace)):
        src_demand = demand_from_row(trace.iloc[epoch - 1])
        tgt_demand = demand_from_row(trace.iloc[epoch])
        required = {workload: min(src_demand[workload], tgt_demand[workload]) for workload in WORKLOADS}
        base_time = float(epoch) * EPOCH_SECONDS
        interval_end = float(epoch + 1) * EPOCH_SECONDS

        ours_target = pq.run_ours_target(
            scenario_id=f"online24_E{epoch:02d}",
            demand=tgt_demand,
            feasible_df=feasible_df,
            prev_state=ours_prev.state,
        )
        stage3_start = time.perf_counter()
        ours_transition = effect_aware_dag.run(
            source_state=ours_prev.state,
            target_state=ours_target.state,
            src_arrival=src_demand,
            tgt_arrival=tgt_demand,
            workload_names=WORKLOADS,
            stage_name=f"online24_E{epoch:02d}_ours_stage3",
            transition_demand_policy="min",
        )
        ours_stage3_sec = time.perf_counter() - stage3_start

        jorm_round = plan_jormungandr_round(
            scenario_id=f"online24_jorm_E{epoch:02d}",
            demand=tgt_demand,
            options=options,
            source_alloc=jorm_prev,
            source_demand=src_demand,
            workload_names=WORKLOADS,
            transition_id=f"online24_E{epoch:02d}_jormungandr",
        )
        jorm_target = jorm_round["target_allocation"]
        jorm_transition = jorm_round["transition_plan"]

        parva_target = allocate_parvagpu_mig(
            scenario_id=f"online24_parva_E{epoch:02d}",
            demand=tgt_demand,
            options=options,
        )

        ours_sim = simulate_transition(
            method="ours",
            source_alloc=ours_prev.result,
            target_alloc=ours_target.result,
            target_state=ours_target.state,
            transition_plan=ours_transition,
            required=required,
            base_time=base_time,
            latency_catalog=latency_catalog,
        )
        jorm_sim = simulate_transition(
            method="jormungandr",
            source_alloc=jorm_prev,
            target_alloc=jorm_target,
            target_state=None,
            transition_plan=jorm_transition,
            required=required,
            base_time=base_time,
            latency_catalog=latency_catalog,
        )

        for sim in [ours_sim, jorm_sim]:
            transition_rows.append(
                {
                    "epoch": epoch,
                    "method": sim["method"],
                    "makespan_sec": sim["makespan_sec"],
                    "slo_violation_duration_sec": sim["slo_violation_duration_sec"],
                    "slo_violation_workload_sec": sim["slo_violation_workload_sec"],
                    "p95_slo_violation_duration_sec": sim["p95_slo_violation_duration_sec"],
                    "p95_slo_violation_workload_sec": sim["p95_slo_violation_workload_sec"],
                    "peak_active_gpu": sim["peak_active_gpu"],
                }
            )
            action_rows.append({"epoch": epoch, "method": sim["method"], **sim["action_counts"]})
            time_rows.extend(sim["time_rows"])
            service_rows.extend(sim["service_rows"])
            request_slo_rows.extend(sim["request_slo_rows"])

        fill_after_transition(time_rows, service_rows, base_time, interval_end, "ours", ours_sim, ours_target.result, tgt_demand)
        fill_after_transition(time_rows, service_rows, base_time, interval_end, "jormungandr", jorm_sim, jorm_target, tgt_demand)
        append_constant_interval(time_rows, service_rows, base_time, interval_end, "parvagpu_mig", parva_target, tgt_demand)

        runtime_rows.append(
            {
                "epoch": epoch,
                "method": "ours",
                "planner_makespan_sec": float(ours_target.stage1_sec + ours_target.stage2_sec + ours_stage3_sec),
            }
        )
        runtime_rows.append(
            {
                "epoch": epoch,
                "method": "jormungandr",
                "planner_makespan_sec": float((jorm_round.get("stage_runtime_sec") or {}).get("allocator_plus_deployer_sec", jorm_round.get("runtime_sec", 0.0))),
            }
        )

        for method, result in [
            ("ours", ours_target.result),
            ("jormungandr", jorm_target),
            ("parvagpu_mig", parva_target),
        ]:
            source = ours_prev.result if method == "ours" else (jorm_prev if method == "jormungandr" else parva_prev)
            sim = pq.allocation_similarity(source, result)
            gpu_pres = pq.gpu_preservation(source, result)
            similarity_rows.append(
                {
                    "epoch": epoch,
                    "method": method,
                    "partition_similarity": sim["partition_similarity"],
                    "exact_workload_similarity": sim["exact_workload_similarity"],
                    "whole_gpu_preservation": gpu_pres["same_gpu_exact_ratio"],
                }
            )
            unused_rows.append(
                {
                    "epoch": epoch,
                    "method": method,
                    "unused_slices": int(7 * result.gpu_count - result.allocated_slices),
                }
            )

        append_epoch_rows(epoch_rows, epoch, trace.iloc[epoch], ours_target.result, jorm_target, parva_target)
        ours_targets.append(ours_target)
        jorm_targets.append(jorm_target)
        parva_targets.append(parva_target)
        ours_prev = ours_target
        jorm_prev = jorm_target
        parva_prev = parva_target

    write_outputs(
        out_dir,
        trace_dir,
        epoch_rows,
        transition_rows,
        action_rows,
        time_rows,
        service_rows,
        request_slo_rows,
        runtime_rows,
        similarity_rows,
        unused_rows,
    )
    plot_all(out_dir)
    if os.environ.get("ONLINE_24H_UPDATE_LATEST", "1") != "0":
        (RESULT_ROOT / "latest_path.txt").write_text(str(out_dir) + "\n", encoding="utf-8")
    print(f"ONLINE_24H_REPLAY_DIR={out_dir}")


def latest_online_trace_dir() -> Path:
    override = os.environ.get("ONLINE_24H_TRACE_DIR")
    if override:
        path = Path(override)
        if path.exists():
            return path
        raise FileNotFoundError(f"ONLINE_24H_TRACE_DIR does not exist: {path}")
    latest = ROOT / "results/online_24h/latest_path.txt"
    if latest.exists():
        path = Path(latest.read_text(encoding="utf-8").strip())
        if path.exists():
            return path
    candidates = sorted((ROOT / "results/online_24h").glob("20*"))
    if not candidates:
        raise FileNotFoundError("No online_24h trace directory found")
    return candidates[-1]


def demand_from_row(row: pd.Series) -> dict[str, float]:
    return {workload: float(row[workload]) for workload in WORKLOADS}


def append_epoch_rows(rows: list[dict[str, Any]], epoch: int, trace_row: pd.Series, ours: Any, jorm: Any, parva: Any) -> None:
    for method, result in [("ours", ours), ("jormungandr", jorm), ("parvagpu_mig", parva)]:
        rows.append(
            {
                "epoch": epoch,
                "time_sec": float(epoch) * EPOCH_SECONDS,
                "hour": float(trace_row["hour"]),
                "method": method,
                "gpu_count": int(result.gpu_count),
                "allocated_slices": int(result.allocated_slices),
                "unused_slices": int(7 * result.gpu_count - result.allocated_slices),
            }
        )


def action_duration(action: dict[str, Any]) -> float:
    action_type = str(action.get("type"))
    if action_type == "wait_instance_drain":
        return ACTION_DURATION_SEC[action_type] * max(1, int(action.get("rounds", 1)))
    return float(ACTION_DURATION_SEC.get(action_type, 0.10))


def simulate_transition(
    *,
    method: str,
    source_alloc: Any,
    target_alloc: Any,
    target_state: Any | None,
    transition_plan: dict[str, Any],
    required: dict[str, float],
    base_time: float,
    latency_catalog: dict[tuple[str, str], dict[str, float | str]],
) -> dict[str, Any]:
    state = SimState(
        active=instances_from_allocation(source_alloc),
        pending={},
        materialized_gpus=set(gpu_ids_from_allocation(source_alloc)),
    )
    target_lookup = instances_from_state(target_state) if target_state is not None else instances_from_allocation(target_alloc)
    rows: list[dict[str, Any]] = []
    service_rows: list[dict[str, Any]] = []
    violation_union = 0.0
    violation_workload = 0.0
    latency_acc: dict[str, Any] = {
        "catalog": latency_catalog,
        "rows": [],
        "violation_union": 0.0,
        "violation_workload": 0.0,
    }
    peak_active_gpu = len(state.materialized_gpus)
    elapsed = 0.0

    if method == "ours":
        phases = list((transition_plan.get("phased_action_plan") or {}).get("phases", []))
        node_by_id = {str(node["id"]): node for node in (transition_plan.get("phased_action_plan") or {}).get("nodes", [])}
        for phase in phases:
            actions = [node_by_id[str(node_id)]["action"] for node_id in phase.get("nodeIds", []) if str(node_id) in node_by_id]
            duration, violation_union, violation_workload = simulate_parallel_phase(
                rows,
                service_rows,
                state,
                actions,
                target_lookup,
                required,
                method,
                base_time + elapsed,
                violation_union,
                violation_workload,
                latency_acc,
            )
            peak_active_gpu = max(peak_active_gpu, len(state.materialized_gpus))
            elapsed += duration
    else:
        for action in transition_plan.get("executed_actions", []):
            duration = action_duration(action)
            violation_union, violation_workload = append_segment(
                rows,
                service_rows,
                state,
                required,
                method,
                base_time + elapsed,
                base_time + elapsed + duration,
                violation_union,
                violation_workload,
                latency_acc,
            )
            apply_action(state, action, target_lookup, method)
            peak_active_gpu = max(peak_active_gpu, len(state.materialized_gpus))
            elapsed += duration

    action_counts = pq.paper_action_counts(method, transition_plan.get("executed_actions", []))
    return {
        "method": method,
        "makespan_sec": elapsed,
        "slo_violation_duration_sec": violation_union,
        "slo_violation_workload_sec": violation_workload,
        "p95_slo_violation_duration_sec": float(latency_acc["violation_union"]),
        "p95_slo_violation_workload_sec": float(latency_acc["violation_workload"]),
        "peak_active_gpu": peak_active_gpu,
        "final_active_gpu": int(target_alloc.gpu_count),
        "time_rows": rows,
        "service_rows": service_rows,
        "request_slo_rows": list(latency_acc["rows"]),
        "action_counts": action_counts,
    }


def simulate_parallel_phase(
    rows: list[dict[str, Any]],
    service_rows: list[dict[str, Any]],
    state: SimState,
    actions: list[dict[str, Any]],
    target_lookup: dict[str, dict[str, Any]],
    required: dict[str, float],
    method: str,
    phase_start: float,
    violation_union: float,
    violation_workload: float,
    latency_acc: dict[str, Any] | None = None,
) -> tuple[float, float, float]:
    if not actions:
        return 0.0, violation_union, violation_workload
    by_finish: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for action in actions:
        by_finish[action_duration(action)].append(action)
    elapsed = 0.0
    for finish in sorted(by_finish):
        finish = float(finish)
        if finish > elapsed + 1e-12:
            violation_union, violation_workload = append_segment(
                rows,
                service_rows,
                state,
                required,
                method,
                phase_start + elapsed,
                phase_start + finish,
                violation_union,
                violation_workload,
                latency_acc,
            )
        for action in sorted(by_finish[finish], key=lambda item: str(item.get("actionKey", item.get("type", "")))):
            apply_action(state, action, target_lookup, method)
        elapsed = finish
    return elapsed, violation_union, violation_workload


def append_segment(
    rows: list[dict[str, Any]],
    service_rows: list[dict[str, Any]],
    state: SimState,
    required: dict[str, float],
    method: str,
    start: float,
    end: float,
    violation_union: float,
    violation_workload: float,
    latency_acc: dict[str, Any] | None = None,
) -> tuple[float, float]:
    duration = max(0.0, float(end) - float(start))
    if duration <= 0:
        return violation_union, violation_workload
    capacity = active_capacity(state)
    violating = False
    for workload in WORKLOADS:
        req = float(required.get(workload, 0.0))
        cap = float(capacity.get(workload, 0.0))
        if method == "jormungandr" and JORMUNGANDR_PAPER_CAPACITY_GUARANTEE:
            cap = max(cap, req)
        if req > 1e-9 and cap + 1e-9 < req:
            violating = True
            violation_workload += duration
        service_rows.append(
            {
                "start_sec": start,
                "end_sec": end,
                "method": method,
                "workload": workload,
                "service_rate": cap,
                "demand_rate": req,
                "service_rate_ratio": cap / req if req > 1e-9 else 1.0,
            }
        )
    if violating:
        violation_union += duration
    if latency_acc is not None:
        append_latency_slo_segment(
            latency_acc,
            state=state,
            required=required,
            method=method,
            start=start,
            end=end,
        )
    rows.append(
        {
            "start_sec": start,
            "end_sec": end,
            "method": method,
            "active_gpu_count": len(state.materialized_gpus),
        }
    )
    return violation_union, violation_workload


def append_latency_slo_segment(
    latency_acc: dict[str, Any],
    *,
    state: SimState,
    required: dict[str, float],
    method: str,
    start: float,
    end: float,
) -> None:
    duration = max(0.0, float(end) - float(start))
    if duration <= 0:
        return
    catalog: dict[tuple[str, str], dict[str, float | str]] = latency_acc["catalog"]
    rows: list[dict[str, Any]] = latency_acc["rows"]
    segment_violating = False
    by_workload: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for inst in state.active.values():
        workload = str(inst.get("workload"))
        if workload:
            by_workload[workload].append(inst)

    for workload in WORKLOADS:
        arrival_rate = float(required.get(workload, 0.0))
        total_requests = arrival_rate * duration
        if total_requests <= 1e-9:
            rows.append(
                {
                    "start_sec": start,
                    "end_sec": end,
                    "method": method,
                    "workload": workload,
                    "arrival_rate": arrival_rate,
                    "request_count": 0.0,
                    "served_count": 0.0,
                    "unserved_count": 0.0,
                    "p95_latency_ms": 0.0,
                    "p95_ttft_ms": 0.0,
                    "p95_tpot_ms": 0.0,
                    "violates_p95_slo": False,
                }
            )
            continue

        active = by_workload.get(workload, [])
        total_capacity = sum(max(0.0, float(inst.get("mu", 0.0))) for inst in active)
        guaranteed_capacity = (
            max(total_capacity, arrival_rate)
            if method == "jormungandr" and JORMUNGANDR_PAPER_CAPACITY_GUARANTEE
            else total_capacity
        )
        served_requests = min(total_requests, guaranteed_capacity * duration)
        unserved_requests = max(0.0, total_requests - served_requests)

        latency_counts: list[tuple[float, float]] = []
        ttft_counts: list[tuple[float, float]] = []
        tpot_counts: list[tuple[float, float]] = []
        if served_requests > 1e-9 and total_capacity > 1e-9:
            for inst in active:
                mu = max(0.0, float(inst.get("mu", 0.0)))
                if mu <= 0:
                    continue
                count = min(served_requests, total_capacity * duration) * (mu / total_capacity)
                entry = catalog[(workload, str(inst["profile"]))]
                if entry["family"] == "vision":
                    latency_counts.append((float(entry["latency_ms_p95"]), count))
                else:
                    ttft_counts.append((float(entry["ttft_ms_p95"]), count))
                    tpot_counts.append((float(entry["tpot_ms_p95"]), count))
        virtual_served = max(0.0, served_requests - min(served_requests, total_capacity * duration))
        if virtual_served > 1e-9:
            append_safe_latency_bucket(workload, virtual_served, latency_counts, ttft_counts, tpot_counts)
        if unserved_requests > 1e-9:
            latency_counts.append((float("inf"), unserved_requests))
            ttft_counts.append((float("inf"), unserved_requests))
            tpot_counts.append((float("inf"), unserved_requests))

        if workload in VISION_LATENCY_SLO_MS:
            p95_latency = weighted_p95(latency_counts, total_requests)
            p95_ttft = 0.0
            p95_tpot = 0.0
            violates = p95_latency > VISION_LATENCY_SLO_MS[workload] + 1e-9
        else:
            p95_latency = 0.0
            p95_ttft = weighted_p95(ttft_counts, total_requests)
            p95_tpot = weighted_p95(tpot_counts, total_requests)
            violates = (
                p95_ttft > LLM_TTFT_SLO_MS[workload] + 1e-9
                or p95_tpot > LLM_TPOT_SLO_MS[workload] + 1e-9
            )

        if violates:
            segment_violating = True
            latency_acc["violation_workload"] = float(latency_acc["violation_workload"]) + duration
        rows.append(
            {
                "start_sec": start,
                "end_sec": end,
                "method": method,
                "workload": workload,
                "arrival_rate": arrival_rate,
                "request_count": total_requests,
                "served_count": served_requests,
                "unserved_count": unserved_requests,
                "p95_latency_ms": p95_latency,
                "p95_ttft_ms": p95_ttft,
                "p95_tpot_ms": p95_tpot,
                "violates_p95_slo": bool(violates),
            }
        )

    if segment_violating:
        latency_acc["violation_union"] = float(latency_acc["violation_union"]) + duration


def weighted_p95(values: list[tuple[float, float]], total_count: float) -> float:
    if total_count <= 1e-9 or not values:
        return 0.0
    threshold = 0.95 * total_count
    cumulative = 0.0
    for value, count in sorted(values, key=lambda item: item[0]):
        cumulative += max(0.0, float(count))
        if cumulative + 1e-9 >= threshold:
            return float(value)
    return float(sorted(values, key=lambda item: item[0])[-1][0])


def append_safe_latency_bucket(
    workload: str,
    count: float,
    latency_counts: list[tuple[float, float]],
    ttft_counts: list[tuple[float, float]],
    tpot_counts: list[tuple[float, float]],
) -> None:
    if workload in VISION_LATENCY_SLO_MS:
        latency_counts.append((0.90 * float(VISION_LATENCY_SLO_MS[workload]), count))
    else:
        ttft_counts.append((0.90 * float(LLM_TTFT_SLO_MS[workload]), count))
        tpot_counts.append((0.90 * float(LLM_TPOT_SLO_MS[workload]), count))


def fill_after_transition(
    time_rows: list[dict[str, Any]],
    service_rows: list[dict[str, Any]],
    base_time: float,
    interval_end: float,
    method: str,
    sim: dict[str, Any],
    target_alloc: Any,
    demand: dict[str, float],
) -> None:
    start = base_time + float(sim["makespan_sec"])
    if start >= interval_end:
        return
    append_constant_interval(time_rows, service_rows, start, interval_end, method, target_alloc, demand)


def append_constant_interval(
    time_rows: list[dict[str, Any]],
    service_rows: list[dict[str, Any]],
    start: float,
    end: float,
    method: str,
    allocation: Any,
    demand: dict[str, float],
) -> None:
    active = instances_from_allocation(allocation)
    state = SimState(active=active, pending={}, materialized_gpus=set(gpu_ids_from_allocation(allocation)))
    append_segment(time_rows, service_rows, state, demand, method, start, end, 0.0, 0.0)


def active_capacity(state: SimState) -> dict[str, float]:
    out: dict[str, float] = defaultdict(float)
    for inst in state.active.values():
        workload = inst.get("workload")
        if workload:
            out[str(workload)] += float(inst.get("mu", 0.0))
    return dict(out)


def apply_action(state: SimState, action: dict[str, Any], target_lookup: dict[str, dict[str, Any]], method: str) -> None:
    action_type = str(action.get("type"))
    if action.get("gpu_id") is not None:
        gpu_id = int(action["gpu_id"])
    else:
        gpu_id = None

    if action_type in {"allocate_gpu", "create_mig_instance"} and gpu_id is not None:
        state.materialized_gpus.add(gpu_id)
        return
    if action_type in {"return_gpu", "return_extra_gpu"} and gpu_id is not None:
        remove_gpu_instances(state, gpu_id, physical_gpu_id=action.get("physical_gpu_id"))
        if not any_instance_on_gpu(state, gpu_id):
            state.materialized_gpus.discard(gpu_id)
        return
    if action_type == "clear_template" and gpu_id is not None:
        if action.get("deleteSlots"):
            remove_action_slots(state, gpu_id, action.get("deleteSlots"), physical_gpu_id=action.get("physical_gpu_id"))
        else:
            remove_gpu_instances(state, gpu_id, physical_gpu_id=action.get("physical_gpu_id"))
        return
    if action_type == "repartition_gpu" and gpu_id is not None:
        # Jormungandr's compact phase uses gradual migration and partial
        # repartitioning; the paper states that serving containers are not
        # interrupted while the compact target is prepared. Do not model this
        # paper-level action as clearing active capacity.
        if method != "jormungandr" or str(action.get("phase")) != "compact":
            remove_gpu_instances(state, gpu_id)
        state.materialized_gpus.add(gpu_id)
        return
    if action_type == "place_instance":
        inst = lookup_action_instance(action, target_lookup)
        if inst:
            state.pending[instance_key(inst)] = inst
        return
    if action_type == "activate_instance_route":
        inst = lookup_action_instance(action, target_lookup)
        if inst:
            key = instance_key(inst)
            state.active[key] = state.pending.pop(key, inst)
        return
    if action_type in {"deactivate_instance_route", "delete_instance"}:
        remove_action_slot(state, action)
        return
    if action_type == "create_container":
        inst = normalize_instance(action.get("instance"))
        if inst:
            state.active[instance_key(inst)] = inst
            state.materialized_gpus.add(int(inst["gpu_id"]))
        return
    if action_type == "delete_container":
        inst = normalize_instance(action.get("instance"))
        if inst:
            state.active.pop(instance_key(inst), None)
        return
    if action_type == "migrate_container":
        src = normalize_instance(action.get("from_instance"))
        tgt = normalize_instance(action.get("to_instance"))
        # Migration is capacity-preserving at the action boundary: old serving
        # capacity remains available during the migration duration, and target
        # capacity replaces it when the action completes.
        if tgt:
            state.active[instance_key(tgt)] = tgt
            state.materialized_gpus.add(int(tgt["gpu_id"]))
        if src:
            state.active.pop(instance_key(src), None)
        return


def lookup_action_instance(action: dict[str, Any], target_lookup: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if action.get("instance"):
        return normalize_instance({**action.get("instance"), "physical_gpu_id": action.get("physical_gpu_id")})
    if action.get("slot") is None or action.get("gpu_id") is None:
        return None
    slot = tuple(action["slot"][:3])
    key = slot_key(int(action["gpu_id"]), slot)
    inst = target_lookup.get(key)
    if inst is not None:
        return {**dict(inst), "physical_gpu_id": action.get("physical_gpu_id")}
    workload = action.get("workload")
    if workload is None:
        return None
    start, end, profile = slot
    return {
        "gpu_id": int(action["gpu_id"]),
        "start": int(start),
        "end": int(end),
        "profile": str(profile),
        "workload": str(workload),
        "batch": action.get("batch"),
        "mu": 0.0,
        "physical_gpu_id": action.get("physical_gpu_id"),
    }


def remove_action_slot(state: SimState, action: dict[str, Any]) -> None:
    if action.get("slot") is None or action.get("gpu_id") is None:
        return
    remove_action_slots(state, int(action["gpu_id"]), [action["slot"]], physical_gpu_id=action.get("physical_gpu_id"))


def remove_action_slots(state: SimState, gpu_id: int, slots: Any, physical_gpu_id: Any | None = None) -> None:
    for raw_slot in list(slots or []):
        if not isinstance(raw_slot, (list, tuple)) or len(raw_slot) < 3:
            continue
        start, end, profile = tuple(raw_slot[:3])
        remove_one_action_slot(state, gpu_id, int(start), int(end), str(profile), physical_gpu_id=physical_gpu_id)


def remove_one_action_slot(state: SimState, gpu_id: int, start: int, end: int, profile: str, physical_gpu_id: Any | None = None) -> None:
    for key in list(state.active.keys()):
        inst = state.active[key]
        if instance_matches_action_slot(inst, gpu_id, start, end, profile, physical_gpu_id):
            state.active.pop(key, None)
    for key in list(state.pending.keys()):
        inst = state.pending[key]
        if instance_matches_action_slot(inst, gpu_id, start, end, profile, physical_gpu_id):
            state.pending.pop(key, None)


def instance_matches_action_slot(
    inst: dict[str, Any],
    gpu_id: int,
    start: int,
    end: int,
    profile: str,
    physical_gpu_id: Any | None = None,
) -> bool:
    if int(inst["gpu_id"]) != int(gpu_id):
        return False
    if int(inst["start"]) != int(start) or int(inst["end"]) != int(end) or str(inst["profile"]) != str(profile):
        return False
    if physical_gpu_id is None or inst.get("physical_gpu_id") is None:
        return True
    return str(inst.get("physical_gpu_id")) == str(physical_gpu_id)


def remove_gpu_instances(state: SimState, gpu_id: int, physical_gpu_id: Any | None = None) -> None:
    for store in [state.active, state.pending]:
        for key in list(store.keys()):
            if int(store[key]["gpu_id"]) != int(gpu_id):
                continue
            if physical_gpu_id is not None and store[key].get("physical_gpu_id") is not None and str(store[key].get("physical_gpu_id")) != str(physical_gpu_id):
                continue
            store.pop(key, None)


def any_instance_on_gpu(state: SimState, gpu_id: int) -> bool:
    for store in [state.active, state.pending]:
        for inst in store.values():
            if int(inst["gpu_id"]) == int(gpu_id):
                return True
    return False


def instances_from_state(state: Any) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for gpu in state.real_gpus():
        for inst in gpu.instances:
            if getattr(inst, "workload", None):
                item = {
                    "gpu_id": int(gpu.gpu_id),
                    "start": int(inst.start),
                    "end": int(inst.end),
                    "profile": str(inst.profile),
                    "workload": str(inst.workload),
                    "batch": int(inst.batch) if inst.batch is not None else None,
                    "mu": float(inst.mu),
                }
                out[slot_key(item["gpu_id"], (item["start"], item["end"], item["profile"]))] = item
    return out


def instances_from_allocation(allocation: Any) -> dict[str, dict[str, Any]]:
    data = allocation.to_dict() if hasattr(allocation, "to_dict") else allocation
    out: dict[str, dict[str, Any]] = {}
    for gpu in data.get("gpus", []):
        for inst in gpu.get("instances", []):
            if inst.get("workload") is None:
                continue
            item = normalize_instance({**inst, "gpu_id": gpu["gpu_id"]})
            if item:
                out[instance_key(item)] = item
    return out


def gpu_ids_from_allocation(allocation: Any) -> list[int]:
    data = allocation.to_dict() if hasattr(allocation, "to_dict") else allocation
    return [int(gpu["gpu_id"]) for gpu in data.get("gpus", [])]


def normalize_instance(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict) or raw.get("workload") is None:
        return None
    item = {
        "gpu_id": int(raw["gpu_id"]),
        "start": int(raw["start"]),
        "end": int(raw["end"]),
        "profile": str(raw["profile"]),
        "workload": str(raw["workload"]),
        "batch": int(raw["batch"]) if raw.get("batch") is not None else None,
        "mu": float(raw.get("mu", 0.0)),
    }
    if raw.get("physical_gpu_id") is not None:
        item["physical_gpu_id"] = str(raw.get("physical_gpu_id"))
    return item


def instance_key(inst: dict[str, Any]) -> str:
    physical = inst.get("physical_gpu_id")
    physical_part = str(physical) if physical is not None else "logical"
    return f"{physical_part}:{inst['gpu_id']}:{inst['start']}:{inst['end']}:{inst['profile']}:{inst['workload']}:{inst.get('batch')}"


def slot_key(gpu_id: int, slot: tuple[Any, Any, Any]) -> str:
    return f"{int(gpu_id)}:{int(slot[0])}:{int(slot[1])}:{slot[2]}"


def write_outputs(
    out_dir: Path,
    trace_dir: Path,
    epoch_rows: list[dict[str, Any]],
    transition_rows: list[dict[str, Any]],
    action_rows: list[dict[str, Any]],
    time_rows: list[dict[str, Any]],
    service_rows: list[dict[str, Any]],
    request_slo_rows: list[dict[str, Any]],
    runtime_rows: list[dict[str, Any]],
    similarity_rows: list[dict[str, Any]],
    unused_rows: list[dict[str, Any]],
) -> None:
    pd.DataFrame(epoch_rows).to_csv(out_dir / "epoch_allocations.csv", index=False)
    pd.DataFrame(transition_rows).to_csv(out_dir / "transition_metrics.csv", index=False)
    pd.DataFrame(action_rows).to_csv(out_dir / "transition_actions.csv", index=False)
    pd.DataFrame(time_rows).to_csv(out_dir / "active_gpu_timeline.csv", index=False)
    pd.DataFrame(service_rows).to_csv(out_dir / "service_rate_timeline.csv", index=False)
    pd.DataFrame(request_slo_rows).to_csv(out_dir / "request_level_slo_timeline.csv", index=False)
    pd.DataFrame(runtime_rows).to_csv(out_dir / "planner_makespan.csv", index=False)
    pd.DataFrame(similarity_rows).to_csv(out_dir / "allocation_similarity.csv", index=False)
    pd.DataFrame(unused_rows).to_csv(out_dir / "unused_slices.csv", index=False)
    (out_dir / "source_trace_dir.txt").write_text(str(trace_dir) + "\n", encoding="utf-8")


def plot_all(out_dir: Path) -> None:
    global PLOT_EPOCH_COUNT
    os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib-cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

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

    transitions = pd.read_csv(out_dir / "transition_metrics.csv")
    epochs = pd.read_csv(out_dir / "epoch_allocations.csv")
    PLOT_EPOCH_COUNT = int(epochs["epoch"].max()) + 1 if not epochs.empty else 48
    runtime = pd.read_csv(out_dir / "planner_makespan.csv")
    time_df = pd.read_csv(out_dir / "active_gpu_timeline.csv")
    service = pd.read_csv(out_dir / "service_rate_timeline.csv")
    similarity = pd.read_csv(out_dir / "allocation_similarity.csv")
    unused = pd.read_csv(out_dir / "unused_slices.csv")
    actions = pd.read_csv(out_dir / "transition_actions.csv")

    boxplot_metric(
        transitions,
        "makespan_sec",
        "Transition makespan (s)",
        FIGURE_ROOT / "online_24h_transition_makespan",
        paired_panel=True,
        yticks=[0, 200, 400, 600, 800],
    )
    boxplot_metric(
        transitions,
        "p95_slo_violation_duration_sec",
        "p95 SLO violation (s)",
        FIGURE_ROOT / "online_24h_slo_violation",
        paired_panel=True,
        yticks=[0.0, 0.025, 0.050, 0.075, 0.100],
    )
    extra_gpu = compute_extra_gpu(transitions, epochs)
    extra_gpu.to_csv(out_dir / "transition_extra_gpu.csv", index=False)
    boxplot_metric(
        extra_gpu,
        "extra_gpu",
        "Extra GPUs",
        FIGURE_ROOT / "online_24h_extra_gpu",
        methods=["ours", "jormungandr"],
        showfliers=True,
        yticks=[0, 1],
    )
    boxplot_metric(
        runtime,
        "planner_makespan_sec",
        "Planner makespan (s)",
        FIGURE_ROOT / "online_24h_planner_makespan",
        yticks=[0.0, 1.5, 3.0, 4.5, 6.0],
    )
    boxplot_metric(
        similarity,
        "partition_similarity",
        "MIG placement\npreservation rate",
        FIGURE_ROOT / "online_24h_partition_preservation",
        percent=True,
        methods=["ours", "jormungandr"],
    )
    boxplot_metric(
        similarity,
        "exact_workload_similarity",
        "Workload placement\npreservation rate",
        FIGURE_ROOT / "online_24h_allocation_similarity",
        percent=True,
        methods=["ours", "jormungandr"],
    )
    if "whole_gpu_preservation" in similarity.columns:
        boxplot_metric(
            similarity,
            "whole_gpu_preservation",
            "Whole-GPU\npreservation rate",
            FIGURE_ROOT / "online_24h_whole_gpu_preservation",
            percent=True,
            methods=["ours", "jormungandr"],
        )
    plot_preservation_summary_boxplots(similarity, FIGURE_ROOT / "online_24h_preservation_rates")
    boxplot_metric(
        unused,
        "unused_slices",
        "Non-serving MIG slices",
        FIGURE_ROOT / "online_24h_unused_slices",
        methods=["ours", "jormungandr"],
    )
    plot_active_gpu(epochs, transitions, FIGURE_ROOT / "online_24h_active_gpu_count")
    plot_service_rate_min_ratio(service, transitions, FIGURE_ROOT / "online_24h_service_rate_min_ratio")
    plot_service_rate_by_workload(service, transitions, FIGURE_ROOT)
    plot_transition_actions(actions, FIGURE_ROOT / "online_24h_transition_actions")
    plot_transition_action_boxplots(actions, FIGURE_ROOT / "online_24h_transition_action_boxplots")


def compute_extra_gpu(transitions: pd.DataFrame, epochs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    counts = {
        (str(row["method"]), int(row["epoch"])): int(row["gpu_count"])
        for _, row in epochs.iterrows()
    }
    for _, row in transitions.iterrows():
        method = str(row["method"])
        epoch = int(row["epoch"])
        current_count = counts.get((method, epoch - 1), 0)
        target_count = counts.get((method, epoch), 0)
        base_count = max(current_count, target_count)
        peak = int(row["peak_active_gpu"])
        rows.append(
            {
                "epoch": epoch,
                "method": method,
                "current_gpu_count": current_count,
                "target_gpu_count": target_count,
                "base_gpu_count": base_count,
                "peak_active_gpu": peak,
                "extra_gpu": max(0, peak - base_count),
            }
        )
    return pd.DataFrame(rows)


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


def boxplot_metric(
    df: pd.DataFrame,
    value: str,
    ylabel: str,
    path: Path,
    percent: bool = False,
    methods: list[str] | None = None,
    paired_panel: bool = False,
    showfliers: bool = False,
    yticks: list[float] | None = None,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    method_order = methods or ["ours", "jormungandr", "parvagpu_mig"]
    methods = [method for method in method_order if method in set(df["method"])]
    data = [df[df["method"] == method][value].to_numpy(dtype=float) for method in methods]
    fig, ax = plt.subplots(figsize=(3.45 if paired_panel else SINGLE_COL_WIDTH_IN, 1.70))
    bp = ax.boxplot(
        data,
        patch_artist=True,
        widths=0.56,
        showfliers=showfliers,
        flierprops={
            "marker": "o",
            "markersize": 3.8,
            "markerfacecolor": "#333333",
            "markeredgecolor": "#333333",
            "alpha": 0.85,
        },
    )
    box_linewidth = 0.9 if paired_panel else 0.8
    for patch, method in zip(bp["boxes"], methods, strict=False):
        patch.set_facecolor(METHOD_COLORS[method])
        patch.set_alpha(0.78)
        patch.set_edgecolor("black")
        patch.set_linewidth(box_linewidth)
    for key in ["whiskers", "caps", "medians"]:
        for artist in bp[key]:
            artist.set_color("black")
            artist.set_linewidth(box_linewidth)
    ax.set_xticks(range(1, len(methods) + 1))
    ax.set_xticklabels([METHOD_LABELS[method] for method in methods])
    ax.set_ylabel(ylabel)
    if paired_panel:
        ax.tick_params(axis="both", labelsize=7.8, width=0.9)
        ax.yaxis.label.set_size(7.8)
    else:
        ax.tick_params(axis="both", labelsize=7.8)
        ax.yaxis.label.set_size(7.8)
    if percent:
        ax.set_ylim(0, 1.05)
        ax.set_yticks(np.linspace(0.0, 1.0, 5))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    if yticks is not None:
        ax.set_yticks(yticks)
        ax.set_yticklabels([f"{tick:g}" for tick in yticks])
        ax.set_ylim(min(yticks), max(yticks) + 0.25)
    ax.grid(axis="y", color="#D9DEE8", linewidth=0.55)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout(pad=0.25)
    match_y_tick_spacing(fig, ax)
    fig.subplots_adjust(left=0.23, right=0.98)
    save_fig(fig, path)


def transition_spans_for_plot(transitions: pd.DataFrame, method: str | None = None) -> list[tuple[float, float]]:
    if method is not None:
        source = transitions[transitions["method"] == method]
        rows = [
            (int(row["epoch"]), float(row["makespan_sec"]))
            for _, row in source.iterrows()
        ]
    else:
        source = transitions[transitions["method"].isin(["ours", "jormungandr"])]
        rows = [
            (int(epoch), float(group["makespan_sec"].max()))
            for epoch, group in source.groupby("epoch")
        ]
    spans = []
    for epoch, makespan in rows:
        start = epoch * EPOCH_SECONDS
        end = start + makespan
        c_start = compressed_time(start)
        c_end = compressed_time(end)
        if c_end > c_start:
            spans.append((c_start, c_end))
    return spans


def add_transition_background(ax: Any, spans: list[tuple[float, float]]) -> None:
    for start, end in spans:
        ax.axvspan(start, end, color="#DDE7FF", alpha=0.70, linewidth=0, zorder=0)


def add_method_transition_backgrounds(ax: Any, transitions: pd.DataFrame) -> None:
    for method in ["jormungandr", "ours"]:
        for start, end in transition_spans_for_plot(transitions, method):
            ax.axvspan(start, end, color=METHOD_COLORS[method], alpha=0.50, linewidth=0, zorder=0)


def plot_active_gpu(epochs: pd.DataFrame, transitions: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt
    import math as _math
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(DOUBLE_COL_WIDTH_IN, 1.59))
    transition_color = "#DDE7FF"
    for epoch in range(1, PLOT_EPOCH_COUNT):
        ax.axvspan(float(epoch), float(epoch) + 0.5, color=transition_color, alpha=0.75, linewidth=0, zorder=0)

    for method in ["jormungandr", "ours"]:
        epoch_counts = (
            epochs[epochs["method"] == method]
            .sort_values("epoch")
            .set_index("epoch")["gpu_count"]
            .to_dict()
        )
        trans = transitions[transitions["method"] == method].set_index("epoch")
        if not epoch_counts:
            continue
        xs: list[float] = [0.0, 1.0]
        ys: list[float] = [float(epoch_counts.get(0, 0)), float(epoch_counts.get(0, 0))]
        for epoch in range(1, PLOT_EPOCH_COUNT):
            target_count = float(epoch_counts.get(epoch, epoch_counts.get(epoch - 1, 0)))
            if epoch in trans.index:
                row = trans.loc[epoch]
                peak = float(row["peak_active_gpu"])
                xs.extend([float(epoch), float(epoch) + 0.5])
                ys.extend([peak, peak])
                xs.extend([float(epoch) + 0.5, float(epoch) + 1.0])
                ys.extend([target_count, target_count])
            else:
                xs.extend([float(epoch), float(epoch) + 1.0])
                ys.extend([target_count, target_count])
        ax.plot(
            xs,
            ys,
            color=METHOD_COLORS[method],
            linewidth=1.0,
            linestyle="-",
            label=METHOD_LABELS[method],
            zorder={"jormungandr": 2, "ours": 3}[method],
        )
    observed_max = max(
        float(epochs[epochs["method"].isin(["ours", "jormungandr"])]["gpu_count"].max() or 0.0),
        float(transitions[transitions["method"].isin(["ours", "jormungandr"])]["peak_active_gpu"].max() or 0.0),
    )
    ymax = max(8, int(_math.ceil((observed_max + 1.0) / 4.0) * 4))
    ax.set_xlim(0, PLOT_EPOCH_COUNT)
    ax.set_ylim(0, ymax)
    ax.set_yticks(range(0, ymax + 1, 4))
    xticks = list(range(0, PLOT_EPOCH_COUNT + 1, 8))
    if xticks[-1] != PLOT_EPOCH_COUNT:
        xticks.append(PLOT_EPOCH_COUNT)
    ax.set_xticks(xticks)
    ax.set_xlabel("Planning round", labelpad=1.5)
    ax.set_ylabel("Active GPU")
    ax.tick_params(axis="y", pad=1.5)
    ax.grid(axis="y", color="#D9DEE8", linewidth=0.55)
    ax.grid(axis="x", color="#EEF2F7", linewidth=0.45)
    handles, labels = ax.get_legend_handles_labels()
    transition_patch = Patch(facecolor=transition_color, edgecolor="none", alpha=0.75, label="Transition")
    ax.legend(
        handles=[*handles, transition_patch],
        frameon=False,
        ncol=3,
        loc="upper left",
        bbox_to_anchor=(0.02, 1.32),
        borderaxespad=0.0,
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=0.8,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.86), pad=0.18)
    save_fig(fig, path)


def plot_service_rate_min_ratio(df: pd.DataFrame, transitions: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    sub = df[df["method"].isin(["ours", "jormungandr"])].copy()
    grouped = (
        sub.groupby(["method", "start_sec", "end_sec"], as_index=False)["service_rate_ratio"]
        .min()
        .sort_values(["method", "start_sec"])
    )
    fig, ax = plt.subplots(figsize=(SINGLE_COL_WIDTH_IN, 2.15))
    add_transition_background(ax, transition_spans_for_plot(transitions))
    for method in ["ours", "jormungandr"]:
        mdf = grouped[grouped["method"] == method].sort_values("start_sec")
        xs: list[float] = []
        ys: list[float] = []
        for _, row in mdf.iterrows():
            ratio = min(float(row["service_rate_ratio"]), 2.5)
            xs.extend([compressed_time(float(row["start_sec"])), compressed_time(float(row["end_sec"]))])
            ys.extend([ratio, ratio])
        ax.plot(xs, ys, color=METHOD_COLORS[method], linewidth=1.6, label=METHOD_LABELS[method])
    ax.axhline(1.0, color="#2A7F2E", linestyle="--", linewidth=0.9, label="Demand")
    ax.set_xlim(0, compressed_plot_end())
    ax.set_ylim(0, 2.55)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Min service / demand")
    ax.grid(axis="y", color="#D9DEE8", linewidth=0.55)
    ax.grid(axis="x", color="#EEF2F7", linewidth=0.45)
    handles, labels = ax.get_legend_handles_labels()
    transition_patch = plt.Rectangle((0, 0), 1, 1, color="#DDE7FF", alpha=0.70, label="Transition")
    ax.legend(
        handles=[*handles, transition_patch],
        frameon=False,
        ncol=4,
        loc="upper left",
        bbox_to_anchor=(0.02, 1.20),
        borderaxespad=0.0,
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=0.8,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.88), pad=0.25)
    save_fig(fig, path)


def compressed_time(actual_sec: float) -> float:
    epoch = int(math.floor(float(actual_sec) / EPOCH_SECONDS))
    if epoch >= PLOT_EPOCH_COUNT:
        return compressed_plot_end()
    offset = float(actual_sec) - epoch * EPOCH_SECONDS
    stride = COMPRESSED_EPOCH_SECONDS + COMPRESSED_EPOCH_GAP_SECONDS
    return epoch * stride + min(offset, COMPRESSED_EPOCH_SECONDS)


def compressed_plot_end() -> float:
    if PLOT_EPOCH_COUNT <= 0:
        return 0.0
    stride = COMPRESSED_EPOCH_SECONDS + COMPRESSED_EPOCH_GAP_SECONDS
    return (PLOT_EPOCH_COUNT - 1) * stride + COMPRESSED_EPOCH_SECONDS


def plot_service_rate_by_workload(df: pd.DataFrame, transitions: pd.DataFrame, figure_root: Path) -> None:
    import matplotlib.pyplot as plt

    sub = df[df["method"] == "ours"].copy()
    transition_spans = transition_spans_for_plot(transitions)
    for workload in WORKLOADS:
        wdf = sub[sub["workload"] == workload].sort_values("start_sec")
        fig, ax = plt.subplots(figsize=(SINGLE_COL_WIDTH_IN, 2.10))
        add_transition_background(ax, transition_spans)
        xs: list[float] = []
        service: list[float] = []
        demand: list[float] = []
        for _, row in wdf.iterrows():
            xs.extend([compressed_time(float(row["start_sec"])), compressed_time(float(row["end_sec"]))])
            service.extend([float(row["service_rate"]), float(row["service_rate"])])
            demand.extend([float(row["demand_rate"]), float(row["demand_rate"])])
        ax.plot(xs, service, color=WORKLOAD_COLORS[workload], linewidth=1.6, label="Active capacity")
        ax.plot(xs, demand, color="#2A7F2E", linewidth=1.0, linestyle="--", label="Demand rate")
        ax.set_xlim(0, compressed_plot_end())
        ymax = max(max(service or [0.0]), max(demand or [0.0]))
        ax.set_ylim(0, ymax * 1.12 if ymax > 0 else 1.0)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Request rate (req/s)")
        ax.set_title(WORKLOAD_LABELS[workload], pad=2)
        ax.grid(axis="y", color="#D9DEE8", linewidth=0.55)
        ax.grid(axis="x", color="#EEF2F7", linewidth=0.45)
        handles, labels = ax.get_legend_handles_labels()
        transition_patch = plt.Rectangle((0, 0), 1, 1, color="#DDE7FF", alpha=0.70, label="Transition")
        ax.legend(
            handles=[*handles, transition_patch],
            frameon=False,
            ncol=3,
            loc="upper left",
            bbox_to_anchor=(0.02, 1.20),
            borderaxespad=0.0,
            handlelength=1.2,
            handletextpad=0.4,
            columnspacing=0.8,
        )
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        fig.tight_layout(rect=(0, 0, 1, 0.88), pad=0.25)
        save_fig(fig, figure_root / f"online_24h_service_rate_{workload}")


def plot_preservation_summary_boxplots(df: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    metrics = [
        ("partition_similarity", "MIG\nplacement"),
        ("exact_workload_similarity", "Workload\nplacement"),
        ("whole_gpu_preservation", "Whole-GPU"),
    ]
    metrics = [(column, label) for column, label in metrics if column in df.columns]
    methods = [method for method in ["ours", "jormungandr"] if method in set(df["method"])]
    centers = np.arange(len(metrics), dtype=float)
    offsets = {"ours": -0.16, "jormungandr": 0.16}
    width = 0.27

    data: list[np.ndarray] = []
    positions: list[float] = []
    colors: list[str] = []
    for metric_idx, (column, _) in enumerate(metrics):
        for method in methods:
            data.append(df[df["method"] == method][column].to_numpy(dtype=float))
            positions.append(centers[metric_idx] + offsets[method])
            colors.append(METHOD_COLORS[method])

    fig, ax = plt.subplots(figsize=(SINGLE_COL_WIDTH_IN, 1.75))
    bp = ax.boxplot(data, positions=positions, widths=width, patch_artist=True, showfliers=False)
    for patch, color in zip(bp["boxes"], colors, strict=False):
        patch.set_facecolor(color)
        patch.set_alpha(0.78)
        patch.set_edgecolor("black")
        patch.set_linewidth(0.8)
    for key in ["whiskers", "caps", "medians"]:
        for artist in bp[key]:
            artist.set_color("black")
            artist.set_linewidth(0.8)

    ax.set_xticks(centers)
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylabel("Preservation\nrate", labelpad=2)
    ax.tick_params(axis="both", labelsize=7.8)
    ax.yaxis.label.set_size(7.8)
    ax.set_ylim(0, 1.05)
    ax.set_yticks(np.linspace(0.0, 1.0, 5))
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.grid(axis="y", color="#D9DEE8", linewidth=0.55)
    ax.set_axisbelow(True)
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=METHOD_COLORS[method], edgecolor="black", linewidth=0.45, label=METHOD_LABELS[method])
        for method in methods
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        ncol=len(methods),
        loc="upper left",
        bbox_to_anchor=(0.19, 0.985),
        borderaxespad=0.0,
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=0.9,
        fontsize=7.8,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.84), pad=0.25)
    match_y_tick_spacing(fig, ax)
    fig.subplots_adjust(left=0.19, right=0.98)
    save_fig(fig, path)


def plot_transition_actions(df: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    components = [
        ("created_pods", "Create pod", "#66BC98"),
        ("deleted_pods", "Delete pod", "#AAD09D"),
        ("created_mig_instances", "Create MIG", "#E3EA96"),
        ("deleted_mig_instances", "Delete MIG", "#FCDCB9"),
    ]
    grouped = df.groupby("method", as_index=False)[[name for name, _, _ in components]].sum()
    methods = [method for method in ["ours", "jormungandr"] if method in set(grouped["method"])]
    x = np.arange(len(methods))
    width = 0.50
    fig, ax = plt.subplots(figsize=(3.45, 1.75))
    for idx, method in enumerate(methods):
        bottom = 0.0
        row = grouped[grouped["method"] == method].iloc[0]
        for value, _, color in components:
            ax.bar(idx, float(row[value]), width=width, bottom=bottom, color=color, edgecolor="black", linewidth=0.45)
            bottom += float(row[value])
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[method] for method in methods])
    ax.set_ylabel("Operations per transition")
    ax.tick_params(axis="both", labelsize=8.4, width=0.9)
    ax.yaxis.label.set_size(9.0)
    ax.grid(axis="y", color="#D9DEE8", linewidth=0.55)
    ax.set_axisbelow(True)
    handles = [Patch(facecolor=color, edgecolor="black", linewidth=0.45, label=label) for _, label, color in components]
    fig.legend(
        handles=handles,
        ncol=2,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.23, 0.96),
        borderaxespad=0.0,
        handlelength=1.15,
        handletextpad=0.35,
        columnspacing=0.95,
        labelspacing=0.20,
        fontsize=8,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.80), pad=0.25)
    match_y_tick_spacing(fig, ax)
    fig.subplots_adjust(left=0.23, right=0.98)
    save_fig(fig, path)


def plot_transition_action_boxplots(df: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    components = [
        ("created_pods", "Create pod"),
        ("deleted_pods", "Delete pod"),
        ("created_mig_instances", "Create MIG"),
        ("deleted_mig_instances", "Delete MIG"),
    ]
    methods = [method for method in ["ours", "jormungandr"] if method in set(df["method"])]
    group_centers = np.arange(len(components), dtype=float)
    offsets = {"ours": -0.16, "jormungandr": 0.16}
    width = 0.27

    data: list[np.ndarray] = []
    positions: list[float] = []
    colors: list[str] = []
    for group_idx, (column, _) in enumerate(components):
        for method in methods:
            data.append(df[df["method"] == method][column].to_numpy(dtype=float))
            positions.append(group_centers[group_idx] + offsets[method])
            colors.append(METHOD_COLORS[method])

    fig, ax = plt.subplots(figsize=(4.37, 1.75))
    bp = ax.boxplot(data, positions=positions, widths=width, patch_artist=True, showfliers=False)
    for patch, color in zip(bp["boxes"], colors, strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.78)
        patch.set_edgecolor("black")
        patch.set_linewidth(0.75)
    for key in ["whiskers", "caps", "medians"]:
        for artist in bp[key]:
            artist.set_color("black")
            artist.set_linewidth(0.75)

    ax.set_xticks(group_centers)
    ax.set_xticklabels([label for _, label in components])
    ax.set_ylabel("Operations\nper transition", labelpad=2)
    ax.tick_params(axis="both", labelsize=7.8)
    ax.yaxis.label.set_size(7.8)
    ax.set_ylim(0, 160)
    ax.set_yticks([0, 40, 80, 120, 160])
    ax.set_yticklabels(["0", "40", "80", "120", "160"])
    ax.grid(axis="y", color="#D9DEE8", linewidth=0.55)
    ax.set_axisbelow(True)
    handles = [
        Patch(facecolor=METHOD_COLORS[method], edgecolor="black", linewidth=0.75, alpha=0.78, label=METHOD_LABELS[method])
        for method in methods
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(0.19, 0.985),
        borderaxespad=0.0,
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=0.8,
        fontsize=7.8,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.84), pad=0.25)
    match_y_tick_spacing(fig, ax)
    fig.subplots_adjust(left=0.19, right=0.98)
    save_fig(fig, path)


def save_fig(fig: Any, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=FIGURE_PAD_IN)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", pad_inches=FIGURE_PAD_IN, dpi=FIGURE_DPI)
    plt.close(fig)


if __name__ == "__main__":
    main()

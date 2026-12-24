"""Evaluate the Stage 1, Stage 2, and Stage 3 continuity contracts.

SW-delta removes only Stage 1's current-aware logical L1 tie-break. SW-W keeps
the Stage 1 result but hides the current allocation from Stage 2. SW-C keeps
the complete SW target and action multiset, then removes only dependency edges
identified by Stage 3's capacity gates before rebuilding the evaluation DAG.
"""

from __future__ import annotations

import copy
import csv
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
RESULT_ROOT = ROOT / "results/stage_contract_ablation"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parents[1] / "algorithms"))
sys.path.insert(0, str(ROOT.parents[1] / "algorithms/slicewise"))

import plan_quality_controlled as pq  # noqa: E402
from gpu_budget_frontier_joint import point_metrics, run_stage3  # noqa: E402
from industrial_transition_probe import industrial_scenarios  # noqa: E402
from migrant_core.allocation_optimizer.milp_extraction import (  # noqa: E402
    extract_instance_demands_from_milp,
)
from migrant_core.transition_planner.internal.dag_format import (  # noqa: E402
    build_phased_action_plan,
)
from migrant_core.transition_planner.internal.state_diff import (  # noqa: E402
    provided_by_workload,
)
from progressive_churn_simulation import SEED, churn_trace, jitter  # noqa: E402
from stage2_exact_milp_scalability import extend_mock_physical_id_pool  # noqa: E402
from stage2_weighted_dag_makespan_legacy_t import (  # noqa: E402
    empirical_action_weights,
    node_weight,
    weighted_critical_path,
)


VARIANTS = ("SW", "SW-delta", "SW-W")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def target_for_variant(
    variant: str,
    *,
    scenario_id: str,
    demand: dict[str, float],
    feasible_df: Any,
    prev_state: Any,
) -> Any:
    if variant == "SW":
        return pq.run_ours_target(
            scenario_id=scenario_id,
            demand=demand,
            feasible_df=feasible_df,
            prev_state=prev_state,
        )
    if variant == "SW-delta":
        return pq.run_ours_target(
            scenario_id=scenario_id,
            demand=demand,
            feasible_df=feasible_df,
            prev_state=prev_state,
            use_stage1_logical_delta=False,
        )
    if variant == "SW-W":
        return pq.run_ours_target(
            scenario_id=scenario_id,
            demand=demand,
            feasible_df=feasible_df,
            prev_state=prev_state,
            stage2_use_prev_state=False,
        )
    raise ValueError(f"unknown variant: {variant}")


def logical_counts_from_milp(milp: dict[str, Any], feasible_df: Any) -> Counter[tuple[str, str]]:
    out: Counter[tuple[str, str]] = Counter()
    for demand in extract_instance_demands_from_milp(milp, feasible_df):
        out[(str(demand["workload"]), str(demand["profile"]))] += int(demand["count"])
    return out


def posthoc_logical_l1(source_state: Any, milp: dict[str, Any], feasible_df: Any) -> int:
    source = Counter(pq.current_workload_profile_counts(source_state))
    target = logical_counts_from_milp(milp, feasible_df)
    return int(sum(abs(int(target[key]) - int(source[key])) for key in source.keys() | target.keys()))


def capacity_edge_keys(action: dict[str, Any]) -> set[str]:
    selected = (action.get("capacityGate") or {}).get("selectedProducerActionKeys") or {}
    return {
        str(key)
        for keys in selected.values()
        for key in (keys if isinstance(keys, list) else [keys])
    }


def without_capacity_edges(plan: dict[str, Any]) -> tuple[dict[str, Any], int]:
    out = copy.deepcopy(plan)
    actions = copy.deepcopy(list(plan.get("executed_actions") or []))
    removed = 0
    for action in actions:
        # Same edges as the k8s planner's stage3Variant "sw-c": capacity-gate
        # producers and the edges that keep temporary capacity until the
        # capacity it stands in for is ready.
        capacity_keys = capacity_edge_keys(action) | {
            str(key) for key in list(action.get("temporaryCapacityCleanupDependsOn") or [])}
        if not capacity_keys:
            continue
        old = [str(key) for key in list(action.get("dependsOnActionKeys") or [])]
        new = [key for key in old if key not in capacity_keys]
        removed += len(old) - len(new)
        if new:
            action["dependsOnActionKeys"] = new
        else:
            action.pop("dependsOnActionKeys", None)
    plan_items = list(((plan.get("final_plan") or {}).get("plan_items") or []))
    out["executed_actions"] = actions
    out["phased_action_plan"] = build_phased_action_plan(
        actions,
        plan_items=plan_items,
        name=f"{plan.get('stage_name', 'stage3')}-without-capacity-edges",
    )
    return out, int(removed)


def earliest_finish_times(
    plan: dict[str, Any],
    weights: dict[str, dict[str, float]],
    model_route_weights: dict[str, float],
) -> dict[str, float]:
    nodes = list((plan.get("phased_action_plan") or {}).get("nodes") or [])
    by_id = {str(node["id"]): node for node in nodes}
    finish: dict[str, float] = {}

    def solve(node_id: str, visiting: set[str]) -> float:
        if node_id in finish:
            return finish[node_id]
        if node_id in visiting:
            raise RuntimeError(f"cycle while scheduling {node_id}")
        visiting.add(node_id)
        node = by_id[node_id]
        deps = [str(dep) for dep in list(node.get("dependsOn") or []) if str(dep) in by_id]
        start = max((solve(dep, visiting) for dep in deps), default=0.0)
        finish[node_id] = start + node_weight(
            node,
            weights,
            model_route_weights,
            "median_model_aware",
        )
        visiting.remove(node_id)
        return finish[node_id]

    for node_id in by_id:
        solve(node_id, set())
    return finish


def modeled_capacity_deficit(
    plan: dict[str, Any],
    weights: dict[str, dict[str, float]],
    model_route_weights: dict[str, float],
) -> dict[str, float]:
    source_state = plan.get("initial_runtime_state")
    required = {
        str(workload): float(value)
        for workload, value in dict((plan.get("final_plan") or {}).get("required") or {}).items()
        if float(value) > 1e-12
    }
    capacity = defaultdict(float, provided_by_workload(source_state))
    finish = earliest_finish_times(plan, weights, model_route_weights)
    events: dict[float, list[tuple[int, str, float]]] = defaultdict(list)
    for node in list((plan.get("phased_action_plan") or {}).get("nodes") or []):
        action = dict(node.get("action") or {})
        when = float(finish[str(node["id"])])
        for record in list(action.get("producesCapacity") or []):
            events[when].append((0, str(record["workload"]), float(record["mu"])))
        for record in list(action.get("consumesCapacity") or []):
            events[when].append((1, str(record["workload"]), -float(record["mu"])))

    def deficits() -> tuple[float, bool, float]:
        values = [max(0.0, 1.0 - capacity[name] / demand) for name, demand in required.items()]
        ratios = [capacity[name] / demand for name, demand in required.items()]
        return sum(values), any(value > 1e-9 for value in values), min(ratios, default=1.0)

    normalized_seconds = 0.0
    any_deficit_seconds = 0.0
    minimum_ratio = deficits()[2]
    previous = 0.0
    for when in sorted(events):
        deficit, any_deficit, ratio = deficits()
        duration = max(0.0, float(when) - previous)
        normalized_seconds += deficit * duration
        if any_deficit:
            any_deficit_seconds += duration
        minimum_ratio = min(minimum_ratio, ratio)
        for _, workload, delta in sorted(events[when], key=lambda item: item[0]):
            capacity[workload] += delta
        minimum_ratio = min(minimum_ratio, deficits()[2])
        previous = float(when)
    return {
        "modeled_capacity_deficit_sec": float(normalized_seconds),
        "modeled_any_deficit_duration_sec": float(any_deficit_seconds),
        "modeled_min_capacity_ratio": float(max(0.0, minimum_ratio)),
    }


def unusable_fragment_slices(state: Any) -> int:
    return sum(
        int(inst.end) - int(inst.start)
        for gpu in state.real_gpus()
        for inst in gpu.instances
        if inst.profile == "unusable"
    )


def row_for(
    *,
    sequence: str,
    transition_id: str,
    change: str,
    variant: str,
    source_round: Any,
    target_round: Any,
    source_demand: dict[str, float],
    target_demand: dict[str, float],
    feasible_df: Any,
    weights: dict[str, dict[str, float]],
    model_route_weights: dict[str, float],
) -> tuple[dict[str, Any], dict[str, Any]]:
    full_plan = run_stage3(
        transition_id=transition_id,
        method=variant,
        source_state=source_round.state,
        target_state=target_round.state,
        source_demand=source_demand,
        target_demand=target_demand,
    )
    plan = full_plan
    removed_edges = 0
    if variant == "SW-C":
        plan, removed_edges = without_capacity_edges(full_plan)
    stage2_metrics = dict(target_round.state.metadata.get("build_metrics", {}) or {})
    metrics = point_metrics(
        transition_id=transition_id,
        change=change,
        method=variant,
        gpu_min=int(target_round.result.gpu_count),
        budget=int(target_round.result.gpu_count),
        source=source_round.result,
        target=target_round.result,
        source_state=source_round.state,
        target_state=target_round.state,
        plan=plan,
        solve_sec=target_round.stage1_sec + target_round.stage2_sec,
        solver_metrics=stage2_metrics,
        weights=weights,
        model_route_weights=model_route_weights,
    )
    metrics.update(
        {
            "sequence": sequence,
            "logical_l1": posthoc_logical_l1(source_round.state, target_round.milp, feasible_df),
            "preservation_rate": (
                float(metrics["preserved_placements"]) / float(metrics["source_instances"])
                if int(metrics["source_instances"]) > 0
                else 1.0
            ),
            "temporary_gpu": max(
                0,
                int(full_plan.get("peak_active_gpu", 0))
                - max(int(metrics["source_gpu_count"]), int(metrics["target_gpu_count"])),
            ),
            "capacity_edges_removed": int(removed_edges),
            "stage1_objective_mode": target_round.milp.get("stage1_objective_mode"),
            "stage2_current_aware": variant not in {"SW-W"},
            "diagnostic_critical_path": True,
            "service_min_ratio": pq.service_rate_coverage(target_round.result, target_demand)[0],
            "unusable_fragment_slices": unusable_fragment_slices(target_round.state),
            **modeled_capacity_deficit(plan, weights, model_route_weights),
        }
    )
    return metrics, full_plan


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for sequence in sorted({str(row["sequence"]) for row in rows}):
        sequence_rows = [row for row in rows if row["sequence"] == sequence]
        for variant in ("SW", "SW-delta", "SW-W", "SW-C"):
            group = [row for row in sequence_rows if row["method"] == variant]
            if not group:
                continue
            out.append(
                {
                    "sequence": sequence,
                    "variant": variant,
                    "transitions": len(group),
                    "mean_gpu": statistics.mean(float(row["target_gpu_count"]) for row in group),
                    "mean_gpu_ratio": statistics.mean(
                        float(row["target_gpu_count"]) / max(1.0, float(row["gpu_min"])) for row in group
                    ),
                    "mean_logical_l1": statistics.mean(float(row["logical_l1"]) for row in group),
                    "mean_preserved": statistics.mean(float(row["preserved_placements"]) for row in group),
                    "mean_preservation_rate": statistics.mean(float(row["preservation_rate"]) for row in group),
                    "mean_actions": statistics.mean(float(row["total_actions"]) for row in group),
                    "mean_critical_path_sec": statistics.mean(
                        float(row["weighted_critical_path_sec"]) for row in group
                    ),
                    "mean_temporary_gpu": statistics.mean(float(row["temporary_gpu"]) for row in group),
                    "total_modeled_capacity_deficit_sec": sum(
                        float(row["modeled_capacity_deficit_sec"]) for row in group
                    ),
                    "total_modeled_any_deficit_duration_sec": sum(
                        float(row["modeled_any_deficit_duration_sec"]) for row in group
                    ),
                    "minimum_modeled_capacity_ratio": min(
                        float(row["modeled_min_capacity_ratio"]) for row in group
                    ),
                }
            )
    return out


def run_controlled(
    feasible_df: Any,
    weights: dict[str, dict[str, float]],
    model_route_weights: dict[str, float],
) -> list[dict[str, Any]]:
    scenarios, transitions = industrial_scenarios()
    rows: list[dict[str, Any]] = []
    for transition_id, change, source_key, target_key in transitions:
        source_demand = scenarios[source_key]
        target_demand = scenarios[target_key]
        source = pq.run_ours_target(
            scenario_id=f"{transition_id}_ablation_source",
            demand=source_demand,
            feasible_df=feasible_df,
            prev_state=None,
        )
        targets = {
            variant: target_for_variant(
                variant,
                scenario_id=f"{transition_id}_{variant}",
                demand=target_demand,
                feasible_df=feasible_df,
                prev_state=source.state,
            )
            for variant in VARIANTS
        }
        for variant, target in targets.items():
            row, _ = row_for(
                sequence="controlled",
                transition_id=transition_id,
                change=change,
                variant=variant,
                source_round=source,
                target_round=target,
                source_demand=source_demand,
                target_demand=target_demand,
                feasible_df=feasible_df,
                weights=weights,
                model_route_weights=model_route_weights,
            )
            rows.append(row)
        sw_c, _ = row_for(
            sequence="controlled",
            transition_id=transition_id,
            change=change,
            variant="SW-C",
            source_round=source,
            target_round=targets["SW"],
            source_demand=source_demand,
            target_demand=target_demand,
            feasible_df=feasible_df,
            weights=weights,
            model_route_weights=model_route_weights,
        )
        rows.append(sw_c)
        print(
            transition_id,
            " ".join(
                f"{row['method']}:W={row['preserved_placements']} ops={row['total_actions']} "
                f"cp={row['weighted_critical_path_sec']:.2f} deficit={row['modeled_capacity_deficit_sec']:.2f}"
                for row in rows[-4:]
            ),
            flush=True,
        )
    return rows


def run_chained(
    feasible_df: Any,
    weights: dict[str, dict[str, float]],
    model_route_weights: dict[str, float],
) -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    trace = [(event_id, label, jitter(demand, rng)) for event_id, label, demand in churn_trace()]
    first_id, _, first_demand = trace[0]
    initial = pq.run_ours_target(
        scenario_id=f"{first_id}_shared_initial",
        demand=first_demand,
        feasible_df=feasible_df,
        prev_state=None,
    )
    current = {variant: initial for variant in VARIANTS}
    previous_demand = first_demand
    rows: list[dict[str, Any]] = []
    for round_idx, (event_id, label, target_demand) in enumerate(trace[1:], start=1):
        sw_source = current["SW"]
        targets = {
            variant: target_for_variant(
                variant,
                scenario_id=f"R{round_idx:02d}_{event_id}_{variant}",
                demand=target_demand,
                feasible_df=feasible_df,
                prev_state=current[variant].state,
            )
            for variant in VARIANTS
        }
        round_rows = []
        for variant, target in targets.items():
            row, _ = row_for(
                sequence="chained",
                transition_id=f"R{round_idx:02d}",
                change=label,
                variant=variant,
                source_round=current[variant],
                target_round=target,
                source_demand=previous_demand,
                target_demand=target_demand,
                feasible_df=feasible_df,
                weights=weights,
                model_route_weights=model_route_weights,
            )
            rows.append(row)
            round_rows.append(row)
        sw_c, _ = row_for(
            sequence="chained",
            transition_id=f"R{round_idx:02d}",
            change=label,
            variant="SW-C",
            source_round=sw_source,
            target_round=targets["SW"],
            source_demand=previous_demand,
            target_demand=target_demand,
            feasible_df=feasible_df,
            weights=weights,
            model_route_weights=model_route_weights,
        )
        rows.append(sw_c)
        round_rows.append(sw_c)
        print(
            f"R{round_idx:02d}",
            " ".join(
                f"{row['method']}:W={row['preserved_placements']} ops={row['total_actions']} "
                f"deficit={row['modeled_capacity_deficit_sec']:.2f}"
                for row in round_rows
            ),
            flush=True,
        )
        current = targets
        previous_demand = target_demand
    return rows


def main() -> None:
    extend_mock_physical_id_pool()
    feasible_df = pq.build_feasible_option_df()
    weights, model_route_weights, weight_rows = empirical_action_weights()
    out_dir = RESULT_ROOT / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "empirical_action_weights.csv", weight_rows)

    controlled = run_controlled(feasible_df, weights, model_route_weights)
    write_csv(out_dir / "controlled.csv", controlled)
    chained = run_chained(feasible_df, weights, model_route_weights)
    write_csv(out_dir / "chained.csv", chained)
    summary = summarize(controlled + chained)
    write_csv(out_dir / "summary.csv", summary)
    (RESULT_ROOT / "latest_path.txt").write_text(str(out_dir) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()

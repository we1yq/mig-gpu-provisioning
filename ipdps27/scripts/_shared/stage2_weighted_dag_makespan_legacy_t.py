from __future__ import annotations

import csv
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
RESULT_ROOT = ROOT / "results/stage2_weighted_dag_makespan_legacy_t"
ACTION_RUNTIME_CSV = ROOT / "results/real3gpu_section432/executor_action_runtime.csv"
GO_REPORT_ROOT = ROOT.parent / "k8s-extension-go/reports"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parents[1] / "algorithms"))
sys.path.insert(0, str(ROOT.parents[1] / "algorithms/slicewise"))

import plan_quality_controlled as pq  # noqa: E402
from migrant_core.transition_planner import effect_aware_dag  # noqa: E402

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover - optional local dependency
    yaml = None


OBJECTIVE_VARIANTS: dict[str, tuple[str, ...]] = {
    "w": ("exact_workload",),
    "w_u": ("exact_workload", "upgrade_workload"),
    "w_m": ("exact_workload", "mig_placement"),
    "w_u_m": ("exact_workload", "upgrade_workload", "mig_placement"),
    "default": ("whole_gpu", "exact_workload", "upgrade_workload", "mig_placement"),
}


FALLBACK_TYPE_ALIASES = {
    "configure_partial_profile": "configure_full_template",
    "configure_empty_gpu": "configure_full_template",
    "apply_mig_template": "configure_full_template",
    "create_instance": "place_instance",
    "remove_instance": "delete_instance",
    "delete_gpu": "clear_template",
    "release_gpu": "return_gpu",
}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def empirical_action_weights() -> tuple[dict[str, dict[str, float]], dict[str, float], list[dict[str, Any]]]:
    samples: dict[str, list[float]] = {}
    with ACTION_RUNTIME_CSV.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("status") != "completed":
                continue
            samples.setdefault(row["type"], []).append(float(row["durationSeconds"]))

    weights: dict[str, dict[str, float]] = {}
    rows: list[dict[str, Any]] = []
    for action_type, values in sorted(samples.items()):
        values = sorted(values)
        weights[action_type] = {
            "mean": float(statistics.mean(values)),
            "median": float(statistics.median(values)),
        }
        rows.append(
            {
                "action_type": action_type,
                "n": len(values),
                "mean_sec": weights[action_type]["mean"],
                "median_sec": weights[action_type]["median"],
                "p90_sec": values[int(0.9 * (len(values) - 1))],
            }
        )
    model_route_weights: dict[str, float] = {}
    if yaml is not None:
        readiness: dict[str, list[float]] = {}
        for path in sorted(GO_REPORT_ROOT.glob("node1-*/plan.yaml")):
            try:
                data = yaml.safe_load(path.read_text())
            except Exception:
                continue
            transition = ((data.get("status") or {}).get("transitionExecution") or {})
            runtime_readiness = transition.get("runtimeReadiness") or {}
            for model, info in runtime_readiness.items():
                if not isinstance(info, dict):
                    continue
                value = info.get("cudaProcessFoundAtSinceDeploymentSeconds")
                if isinstance(value, (int, float)):
                    readiness.setdefault(str(model), []).append(float(value))
        for model, values in readiness.items():
            if values:
                model_route_weights[model] = float(statistics.median(values))
                rows.append(
                    {
                        "action_type": "activate_instance_route",
                        "model": model,
                        "n": len(values),
                        "mean_sec": float(statistics.mean(values)),
                        "median_sec": model_route_weights[model],
                        "p90_sec": sorted(values)[int(0.9 * (len(values) - 1))],
                    }
                )

    return weights, model_route_weights, rows


def action_type(node: dict[str, Any]) -> str:
    action = node.get("action") or {}
    return str(action.get("type") or node.get("type") or "")


def model_key(workload: str) -> str:
    if workload.startswith("gpt2"):
        return "gpt2"
    if workload.startswith("llama"):
        return "llama"
    return workload


def node_weight(
    node: dict[str, Any],
    weights: dict[str, dict[str, float]],
    model_route_weights: dict[str, float],
    mode: str,
) -> float:
    action_type_name = action_type(node)
    if mode == "median_model_aware" and action_type_name == "activate_instance_route":
        workload = str((node.get("action") or {}).get("workload") or "")
        model = model_key(workload)
        if model in model_route_weights:
            return model_route_weights[model]
        mode = "median"
    elif mode == "median_model_aware":
        mode = "median"
    if action_type_name in weights:
        return weights[action_type_name][mode]
    alias = FALLBACK_TYPE_ALIASES.get(action_type_name)
    if alias and alias in weights:
        return weights[alias][mode]
    return 0.0


def weighted_critical_path(
    plan: dict[str, Any],
    weights: dict[str, dict[str, float]],
    model_route_weights: dict[str, float],
    mode: str,
) -> dict[str, Any]:
    dag = plan.get("phased_action_plan") or {}
    nodes = list(dag.get("nodes") or [])
    by_id = {str(node["id"]): node for node in nodes}
    memo: dict[str, float] = {}
    next_hop: dict[str, str | None] = {}

    dependents: dict[str, list[str]] = {node_id: [] for node_id in by_id}
    for node in nodes:
        node_id = str(node["id"])
        for dep in node.get("dependsOn") or []:
            dep_id = str(dep)
            if dep_id in dependents:
                dependents[dep_id].append(node_id)

    def longest_to_end(node_id: str) -> float:
        if node_id in memo:
            return memo[node_id]
        node = by_id[node_id]
        weight = node_weight(node, weights, model_route_weights, mode)
        children = dependents.get(node_id) or []
        if not children:
            memo[node_id] = weight
            next_hop[node_id] = None
            return memo[node_id]
        best_child = max(children, key=longest_to_end)
        next_hop[node_id] = best_child
        memo[node_id] = weight + longest_to_end(best_child)
        return memo[node_id]

    if not nodes:
        return {
            "weighted_critical_path_sec": 0.0,
            "weighted_total_work_sec": 0.0,
            "critical_path_node_count": 0,
            "critical_path_types": "",
        }

    roots = [str(node["id"]) for node in nodes if not node.get("dependsOn")]
    start = max(roots, key=longest_to_end) if roots else max(by_id, key=longest_to_end)
    path_ids: list[str] = []
    cur: str | None = start
    while cur:
        path_ids.append(cur)
        cur = next_hop.get(cur)
    path_types = [action_type(by_id[node_id]) for node_id in path_ids]
    type_counts = Counter(action_type(node) for node in nodes)

    return {
        "weighted_critical_path_sec": float(longest_to_end(start)),
        "weighted_total_work_sec": float(
            sum(node_weight(node, weights, model_route_weights, mode) for node in nodes)
        ),
        "critical_path_node_count": len(path_ids),
        "critical_path_types": " -> ".join(path_types),
        "phase_count": int(dag.get("phaseCount") or 0),
        "unweighted_critical_path_length": int(dag.get("criticalPathLength") or 0),
        "node_count": len(nodes),
        **{f"count_{key}": int(value) for key, value in sorted(type_counts.items())},
    }


def main() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    out_dir = RESULT_ROOT / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    weights, model_route_weights, weight_rows = empirical_action_weights()
    write_csv(out_dir / "empirical_action_weights.csv", weight_rows)

    feasible_df = pq.build_feasible_option_df()
    source_cache: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []

    for transition_id, change, source_key, target_key in pq.TRANSITIONS:
        source_demand = pq.TRACE_SCENARIOS[source_key]
        target_demand = pq.TRACE_SCENARIOS[target_key]
        if source_key not in source_cache:
            source_cache[source_key] = pq.run_ours_target(
                scenario_id=f"{transition_id}_source_weighted_dag",
                demand=source_demand,
                feasible_df=feasible_df,
                prev_state=None,
            )
        current = source_cache[source_key]

        for variant, objective_order in OBJECTIVE_VARIANTS.items():
            target = pq.run_ours_target(
                scenario_id=f"{transition_id}_{variant}_weighted_dag",
                demand=target_demand,
                feasible_df=feasible_df,
                prev_state=current.state,
                stage2_kwargs={"objective_order": objective_order},
            )
            plan = effect_aware_dag.run(
                source_state=current.state,
                target_state=target.state,
                src_arrival=source_demand,
                tgt_arrival=target_demand,
                workload_names=pq.WORKLOADS,
                stage_name=f"{transition_id}_{variant}_weighted_dag",
                transition_demand_policy="min",
            )
            actions = pq.slicewise_paper_action_counts(plan.get("executed_actions", []))
            sim = pq.allocation_similarity(current.result, target.result)
            row_base = {
                "transition": transition_id,
                "change": change,
                "variant": variant,
                "objective_order": ",".join(objective_order),
                "target_gpu_count": int(target.result.gpu_count),
                "workload_placement_preservation": float(sim["exact_workload_similarity"]),
                "mig_placement_preservation": float(sim["partition_similarity"]),
                "pod_actions": int(actions["created_pods"] + actions["deleted_pods"]),
                "mig_actions": int(actions["created_mig_instances"] + actions["deleted_mig_instances"]),
                "total_abstract_actions": int(actions["total_abstract_actions"]),
                "stage1_sec": float(target.stage1_sec),
                "stage2_sec": float(target.stage2_sec),
            }
            for mode in ("median", "mean", "median_model_aware"):
                rows.append(
                    {
                        **row_base,
                        "weight_mode": mode,
                        **weighted_critical_path(plan, weights, model_route_weights, mode),
                    }
                )
            print(
                f"{transition_id} {variant}: "
                f"actions={actions['total_abstract_actions']} "
                f"medianCP={rows[-2]['weighted_critical_path_sec']:.2f}s "
                f"meanCP={rows[-1]['weighted_critical_path_sec']:.2f}s",
                flush=True,
            )

    write_csv(out_dir / "weighted_dag_makespan.csv", rows)
    (RESULT_ROOT / "latest_path.txt").write_text(str(out_dir) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()

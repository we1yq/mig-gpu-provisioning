from __future__ import annotations

import argparse
import pickle
import csv
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any
import rerun_paths as rp


ROOT = Path(__file__).resolve().parent
RESULT_ROOT = rp.results("4.2", "results/industrial_transition_probe")

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parents[1] / "algorithms"))
sys.path.insert(0, str(ROOT.parents[1] / "algorithms/slicewise"))

import plan_quality_controlled as pq  # noqa: E402
from baselines.affinity_first import allocate_affinity_first_parvagpu  # noqa: E402
from baselines.common import (  # noqa: E402
    FULL_PHYSICAL_REALIZATIONS,
    AllocationResult,
    GPUAllocation,
    intervals_for_profiles,
)
from baselines.jormungandr_round import plan_jormungandr_round  # noqa: E402
from baselines.parvagpu import allocate_parvagpu_mig  # noqa: E402
from migrant_core.state import ClusterState, GPUState, MigInstance  # noqa: E402
from migrant_core.transition_planner import effect_aware_dag  # noqa: E402
from eval_run_metadata import base_run_config, solve_record, write_run_config  # noqa: E402


def scale(demand: dict[str, float], factor: float) -> dict[str, float]:
    return {workload: float(demand[workload]) * float(factor) for workload in pq.WORKLOADS}


def demand(**kwargs: float) -> dict[str, float]:
    row = {workload: 0.0 for workload in pq.WORKLOADS}
    row.update({workload: float(value) for workload, value in kwargs.items()})
    return row


def industrial_scenarios() -> tuple[dict[str, dict[str, float]], list[tuple[str, str, str, str]]]:
    base = pq.demand_for("base_mix")
    scaled = pq.demand_for("scaled_mix")
    off_peak = scale(base, 0.65)
    peak = scaled
    vision_heavy = demand(
        resnet50_image=3200.0,
        vgg16_image=1350.0,
        vit_base_image=1050.0,
        gpt2_p64_o64=0.25,
        gpt2_p512_o512=0.25,
        llama_p1024_o128=0.05,
        llama_p2048_o64=0.05,
    )
    llm_heavy = demand(
        resnet50_image=900.0,
        vgg16_image=350.0,
        vit_base_image=420.0,
        gpt2_p64_o64=2.0,
        gpt2_p512_o512=3.0,
        llama_p1024_o128=13.0,
        llama_p2048_o64=2.2,
    )
    base_no_hot = dict(base)
    base_no_hot["llama_p1024_o128"] = 0.05
    base_no_hot["llama_p2048_o64"] = 0.05
    hot_arrival = dict(base_no_hot)
    hot_arrival["llama_p1024_o128"] = 10.0
    hot_arrival["llama_p2048_o64"] = 1.6

    scenarios = {
        "off_peak": off_peak,
        "peak": peak,
        "vision_heavy": vision_heavy,
        "llm_heavy": llm_heavy,
        "base_no_hot": base_no_hot,
        "hot_arrival": hot_arrival,
    }
    transitions = [
        ("T0", "Diurnal scale-up", "off_peak", "peak"),
        ("T1", "Post-peak compaction", "peak", "off_peak"),
        ("T2", "Vision-to-LLM mix shift", "vision_heavy", "llm_heavy"),
        ("T3", "LLM-to-vision mix shift", "llm_heavy", "vision_heavy"),
        ("T4", "Hot model arrival", "base_no_hot", "hot_arrival"),
        ("T5", "Hot model departure", "hot_arrival", "base_no_hot"),
    ]
    return scenarios, transitions


def allocation_to_state(allocation: Any) -> ClusterState:
    gpus = []
    for gpu in sorted(allocation.gpus, key=lambda item: int(item.gpu_id)):
        instances = []
        cur = 0
        for inst in sorted(gpu.instances, key=lambda item: (int(item.start), int(item.end), str(item.profile))):
            if int(inst.start) > cur:
                instances.append(MigInstance(start=cur, end=int(inst.start), profile="void"))
            instances.append(
                MigInstance(
                    start=int(inst.start),
                    end=int(inst.end),
                    profile=str(inst.profile),
                    workload=str(inst.workload),
                    batch=inst.batch,
                    mu=float(inst.mu),
                )
            )
            cur = max(cur, int(inst.end))
        if cur < 7:
            instances.append(MigInstance(start=cur, end=7, profile="void"))
        gpus.append(GPUState(gpu_id=int(gpu.gpu_id), instances=instances))
    return ClusterState(gpus=gpus, metadata={"source": "allocation_result_to_state"})


FULL_LAYOUT_SLOTS = [
    tuple((slot.start, slot.end, slot.profile) for slot in intervals_for_profiles(realization))
    for realization in FULL_PHYSICAL_REALIZATIONS
]


def fragment_metrics(allocation: Any) -> dict[str, int]:
    usable_count = 0
    usable_slices = 0
    unusable_count = 0
    unusable_slices = 0
    largest_usable_fragment_slices = 0
    for gpu in allocation.gpus:
        occupied = {
            (int(inst.start), int(inst.end), str(inst.profile))
            for inst in gpu.instances
        }
        full_slots = choose_full_layout_slots(occupied)
        free_slots = [slot for slot in full_slots if slot not in occupied]
        unusable = complement_intervals(full_slots)
        usable_count += len(free_slots)
        usable_slices += sum(end - start for start, end, _ in free_slots)
        unusable_count += len(unusable)
        unusable_slices += sum(end - start for start, end in unusable)
        largest_usable_fragment_slices = max(
            largest_usable_fragment_slices,
            max((end - start for start, end, _ in free_slots), default=0),
        )
    return {
        "usable_fragment_count": int(usable_count),
        "usable_fragment_slices": int(usable_slices),
        "unusable_fragment_count": int(unusable_count),
        "unusable_fragment_slices": int(unusable_slices),
        "total_fragment_count": int(usable_count + unusable_count),
        "total_fragment_slices": int(usable_slices + unusable_slices),
        "largest_usable_fragment_slices": int(largest_usable_fragment_slices),
    }


def choose_full_layout_slots(occupied: set[tuple[int, int, str]]) -> tuple[tuple[int, int, str], ...]:
    candidates = [
        slots
        for slots in FULL_LAYOUT_SLOTS
        if occupied.issubset(set(slots))
    ]
    if not candidates:
        # Fall back to treating all unoccupied slices as usable when the input
        # placement is not represented by the known A100 realizations.
        return tuple(sorted(occupied))
    return min(
        candidates,
        key=lambda slots: (
            sum(end - start for start, end in complement_intervals(slots)),
            len(complement_intervals(slots)),
            len([slot for slot in slots if slot not in occupied]),
            tuple(slots),
        ),
    )


def complement_intervals(slots: tuple[tuple[int, int, str], ...]) -> list[tuple[int, int]]:
    out = []
    cur = 0
    for start, end, _ in sorted(slots, key=lambda item: (item[0], item[1], item[2])):
        start = int(start)
        end = int(end)
        if start > cur:
            out.append((cur, start))
        cur = max(cur, end)
    if cur < 7:
        out.append((cur, 7))
    return out


def _records_by_gpu(allocation: Any) -> dict[int, list[dict[str, Any]]]:
    records: dict[int, list[dict[str, Any]]] = {}
    for row in pq.instance_records(allocation):
        records.setdefault(int(row["gpu_id"]), []).append(row)
    return records


def _exact_pair_score(source_records: list[dict[str, Any]], target_records: list[dict[str, Any]]) -> int:
    source = Counter(
        (int(row["start"]), int(row["end"]), str(row["profile"]), str(row["workload"]))
        for row in source_records
    )
    target = Counter(
        (int(row["start"]), int(row["end"]), str(row["profile"]), str(row["workload"]))
        for row in target_records
    )
    return int(sum((source & target).values()))


def _max_weight_matching_pairs(weights: list[list[int]]) -> list[tuple[int, int]]:
    """Maximum rectangular bipartite matching pairs for small E1 allocations."""

    if not weights or not weights[0]:
        return []
    left_count = len(weights)
    right_count = len(weights[0])
    source = left_count + right_count
    sink = source + 1
    graph: list[list[dict[str, int]]] = [[] for _ in range(sink + 1)]

    def add_edge(u: int, v: int, cap: int, cost: int) -> None:
        graph[u].append({"to": v, "rev": len(graph[v]), "cap": cap, "cost": cost})
        graph[v].append({"to": u, "rev": len(graph[u]) - 1, "cap": 0, "cost": -cost})

    for left in range(left_count):
        add_edge(source, left, 1, 0)
    for right in range(right_count):
        add_edge(left_count + right, sink, 1, 0)
    for left, row in enumerate(weights):
        for right, weight in enumerate(row):
            add_edge(left, left_count + right, 1, -int(weight))

    flow_goal = min(left_count, right_count)
    node_count = len(graph)
    for _ in range(flow_goal):
        dist = [10**12] * node_count
        in_queue = [False] * node_count
        prev_node = [-1] * node_count
        prev_edge = [-1] * node_count
        queue = [source]
        dist[source] = 0
        in_queue[source] = True
        while queue:
            u = queue.pop(0)
            in_queue[u] = False
            for edge_idx, edge in enumerate(graph[u]):
                if edge["cap"] <= 0:
                    continue
                v = edge["to"]
                nd = dist[u] + edge["cost"]
                if nd < dist[v]:
                    dist[v] = nd
                    prev_node[v] = u
                    prev_edge[v] = edge_idx
                    if not in_queue[v]:
                        queue.append(v)
                        in_queue[v] = True
        if prev_node[sink] < 0:
            break
        v = sink
        while v != source:
            u = prev_node[v]
            edge_idx = prev_edge[v]
            edge = graph[u][edge_idx]
            edge["cap"] -= 1
            graph[v][edge["rev"]]["cap"] += 1
            v = u

    pairs: list[tuple[int, int]] = []
    for left in range(left_count):
        for edge in graph[left]:
            right = int(edge["to"]) - left_count
            if 0 <= right < right_count and edge["cap"] == 0:
                pairs.append((left, right))
    return pairs


def _max_weight_matching_score(weights: list[list[int]]) -> int:
    """Maximum rectangular bipartite matching score for small E1 allocations."""

    return int(sum(weights[left][right] for left, right in _max_weight_matching_pairs(weights)))


def oracle_gpu_remapped_exact_preservation(source: Any, target: Any) -> int:
    source_by_gpu = _records_by_gpu(source)
    target_by_gpu = _records_by_gpu(target)
    source_ids = sorted(source_by_gpu)
    target_ids = sorted(target_by_gpu)
    if not source_ids or not target_ids:
        return 0

    if len(target_ids) <= len(source_ids):
        weights = [
            [_exact_pair_score(source_by_gpu[source_id], target_by_gpu[target_id]) for source_id in source_ids]
            for target_id in target_ids
        ]
    else:
        weights = [
            [_exact_pair_score(source_by_gpu[source_id], target_by_gpu[target_id]) for target_id in target_ids]
            for source_id in source_ids
        ]
    return _max_weight_matching_score(weights)


def _batch_key(batch: Any) -> str:
    if batch is None:
        return ""
    try:
        return str(int(batch))
    except (TypeError, ValueError):
        return str(batch)


def _configuration_pair_score(source_records: list[dict[str, Any]], target_records: list[dict[str, Any]]) -> int:
    source = Counter(
        (str(row["profile"]), str(row["workload"]), _batch_key(row.get("batch")))
        for row in source_records
    )
    target = Counter(
        (str(row["profile"]), str(row["workload"]), _batch_key(row.get("batch")))
        for row in target_records
    )
    return int(sum((source & target).values()))


def jorm_guided_exact_preservation(source: Any, target: Any) -> int:
    """Count exact preservation after Jormungandr-style GPU configuration matching.

    Jormungandr's allocator compares per-GPU configuration multisets
    (profile, workload, batch), not stable physical GPU ids. For the
    preservation metric, we first perform a one-to-one target-to-source GPU
    matching using that configuration similarity, then count exact
    (start, end, profile, workload) placements under the chosen mapping.
    """

    source_by_gpu = _records_by_gpu(source)
    target_by_gpu = _records_by_gpu(target)
    source_ids = sorted(source_by_gpu)
    target_ids = sorted(target_by_gpu)
    if not source_ids or not target_ids:
        return 0

    max_exact = max((len(records) for records in source_by_gpu.values()), default=0)
    big = max_exact + 1
    weights = [
        [
            (
                big * _configuration_pair_score(source_by_gpu[source_id], target_by_gpu[target_id])
                + _exact_pair_score(source_by_gpu[source_id], target_by_gpu[target_id])
            )
            for source_id in source_ids
        ]
        for target_id in target_ids
    ]
    return int(
        sum(
            _exact_pair_score(source_by_gpu[source_ids[source_idx]], target_by_gpu[target_ids[target_idx]])
            for target_idx, source_idx in _max_weight_matching_pairs(weights)
        )
    )


def remap_target_gpu_ids(source: Any, target: AllocationResult, *, method: str) -> AllocationResult:
    """Materialize a baseline's logical GPU matching as stable physical IDs."""

    source_by_gpu = _records_by_gpu(source)
    target_by_gpu = _records_by_gpu(target)
    source_ids = sorted(source_by_gpu)
    target_ids = sorted(target_by_gpu)
    if not source_ids or not target_ids:
        return target

    max_exact = max((len(records) for records in source_by_gpu.values()), default=0)
    big = max_exact + 1
    weights: list[list[int]] = []
    for target_id in target_ids:
        row = []
        for source_id in source_ids:
            exact = _exact_pair_score(source_by_gpu[source_id], target_by_gpu[target_id])
            if method == "jormungandr":
                config = _configuration_pair_score(source_by_gpu[source_id], target_by_gpu[target_id])
                row.append(big * config + exact)
            else:
                row.append(exact)
        weights.append(row)

    assigned = {
        target_ids[target_idx]: source_ids[source_idx]
        for target_idx, source_idx in _max_weight_matching_pairs(weights)
    }
    used_ids = set(assigned.values())
    next_id = max(source_ids, default=-1) + 1
    for target_id in target_ids:
        if target_id in assigned:
            continue
        while next_id in used_ids:
            next_id += 1
        assigned[target_id] = next_id
        used_ids.add(next_id)
        next_id += 1

    remapped_gpus = tuple(
        sorted(
            (
                GPUAllocation(gpu_id=int(assigned[int(gpu.gpu_id)]), instances=gpu.instances)
                for gpu in target.gpus
            ),
            key=lambda gpu: int(gpu.gpu_id),
        )
    )
    metadata = dict(target.metadata)
    metadata["gpu_id_mapping"] = {str(key): int(value) for key, value in sorted(assigned.items())}
    metadata["gpu_id_mapping_policy"] = (
        "configuration_then_exact" if method == "jormungandr" else "max_exact_placement"
    )
    return AllocationResult(
        method=target.method,
        scenario_id=target.scenario_id,
        feasible=target.feasible,
        gpus=remapped_gpus,
        runtime_sec=target.runtime_sec,
        stage_runtime_sec=dict(target.stage_runtime_sec),
        metadata=metadata,
    )


def source_normalized_workload_preservation(source: Any, target: Any, *, method: str) -> dict[str, Any]:
    source_instances = len(pq.instance_records(source))
    raw = pq.allocation_similarity(source, target)
    raw_preserved = int(raw["preserved_placements"])
    if method == "parvagpu_mig":
        mapped_preserved = oracle_gpu_remapped_exact_preservation(source, target)
        metric_kind = "oracle_gpu_remap"
    elif method == "jormungandr":
        mapped_preserved = jorm_guided_exact_preservation(source, target)
        metric_kind = "jorm_configuration_guided_map"
    else:
        mapped_preserved = raw_preserved
        metric_kind = "raw_gpu_id"
    denominator = float(source_instances)
    return {
        "exact_workload_source_preservation_raw": (
            float(raw_preserved) / denominator if source_instances > 0 else 1.0
        ),
        "exact_workload_source_preservation": (
            float(mapped_preserved) / denominator if source_instances > 0 else 1.0
        ),
        "preserved_placements_raw": int(raw_preserved),
        "preserved_placements_mapped": int(mapped_preserved),
        "source_instances": int(source_instances),
        "preservation_mapping": metric_kind,
        "target_instances": int(raw["target_instances"]),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    out = RESULT_ROOT / time.strftime("%Y%m%d-%H%M%S")
    (out / "targets").mkdir(parents=True, exist_ok=True)
    if args.repeats <= 0:
        raise ValueError("--repeats must be positive")

    scenarios, transitions = industrial_scenarios()
    feasible_df = pq.build_feasible_option_df()
    options = pq.serving_options_from_df(feasible_df)
    rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    run_config = base_run_config(root=ROOT.parent, experiment="4.2_controlled_target_quality")
    run_config["repeats"] = int(args.repeats)
    run_config["source_construction"] = (
        "cold-start minimum-GPU SliceWise source; no current-allocation preservation objective"
    )

    for transition_id, change, source_key, target_key in transitions:
        print("START", transition_id, "source", flush=True)
        source_demand = scenarios[source_key]
        target_demand = scenarios[target_key]
        current = pq.run_ours_target(
            scenario_id=f"{transition_id}_source_industrial",
            demand=source_demand,
            feasible_df=feasible_df,
            prev_state=None,
        )
        run_config["solves"].append(
            solve_record(
                scenario_id=f"{transition_id}_source_industrial",
                role="frozen_source",
                ours_round=current,
            )
        )

        (out / "targets" / f"{transition_id}_source.pkl").write_bytes(pickle.dumps(current))

        for repeat in range(args.repeats):
            print("START", transition_id, repeat, "targets", flush=True)
            ours = pq.run_ours_target(
                scenario_id=f"{transition_id}_ours_industrial_r{repeat}",
                demand=target_demand,
                feasible_df=feasible_df,
                prev_state=current.state,
            )
            run_config["solves"].append(
                solve_record(
                    scenario_id=f"{transition_id}_ours_industrial_r{repeat}",
                    role="target",
                    ours_round=ours,
                )
            )
            affinity_start = time.perf_counter()
            affinity = allocate_affinity_first_parvagpu(
                scenario_id=f"{transition_id}_affinity_industrial_r{repeat}",
                demand=target_demand,
                options=options,
                source_alloc=current.result,
            )
            affinity_sec = time.perf_counter() - affinity_start
            parva_raw = allocate_parvagpu_mig(
                scenario_id=f"{transition_id}_parva_industrial_r{repeat}",
                demand=target_demand,
                options=options,
            )
            parva = remap_target_gpu_ids(current.result, parva_raw, method="parvagpu_mig")
            jorm = plan_jormungandr_round(
                scenario_id=f"{transition_id}_jorm_industrial_r{repeat}",
                demand=target_demand,
                options=options,
                source_alloc=current.result,
                source_demand=source_demand,
                workload_names=pq.WORKLOADS,
                transition_id=f"{transition_id}_jorm_transition_r{repeat}",
            )
            jorm_target = remap_target_gpu_ids(
                current.result,
                jorm["target_allocation"],
                method="jormungandr",
            )
            targets = [
                ("ours", ours.result, ours.state, ours.stage1_sec + ours.stage2_sec),
                (
                    "affinity_first_parvagpu",
                    affinity,
                    allocation_to_state(affinity),
                    affinity_sec,
                ),
                (
                    "parvagpu_mig",
                    parva,
                    allocation_to_state(parva),
                    float(parva.runtime_sec),
                ),
                (
                    "jormungandr",
                    jorm_target,
                    allocation_to_state(jorm_target),
                    float(jorm["stage_runtime_sec"]["allocator_sec"]),
                ),
            ]
            if not all(result.feasible for _, result, _, _ in targets):
                failed = [method for method, result, _, _ in targets if not result.feasible]
                raise RuntimeError(f"Infeasible targets for {transition_id} repeat {repeat}: {failed}")
            (out / "targets" / f"{transition_id}_r{repeat}.pkl").write_bytes(pickle.dumps(dict(
                source=current, ours=ours, targets=targets, source_demand=source_demand, target_demand=target_demand)))
            optimal_gpu_count = int(ours.result.gpu_count)

            for method, result, state, target_sec in targets:
                preservation = source_normalized_workload_preservation(
                    current.result,
                    result,
                    method=method,
                )
                sim = pq.allocation_similarity(current.result, result)
                stage3_start = time.perf_counter()
                plan = effect_aware_dag.run(
                    source_state=current.state,
                    target_state=state,
                    src_arrival=source_demand,
                    tgt_arrival=target_demand,
                    workload_names=pq.WORKLOADS,
                    stage_name=f"{transition_id}_{method}_industrial_r{repeat}_stage3",
                    transition_demand_policy="min",
                )
                stage3_sec = time.perf_counter() - stage3_start
                if not bool(plan.get("reached_target")):
                    raise RuntimeError(
                        f"Stage 3 preview failed for {transition_id}/{method}/repeat={repeat}"
                    )
                rows.append(
                    {
                        "repeat": int(repeat),
                        "transition": transition_id,
                        "change": change,
                        "source": source_key,
                        "target": target_key,
                        "method": method,
                        "source_gpu_count": int(current.result.gpu_count),
                        "gpu_count": int(result.gpu_count),
                        "optimal_gpu_count": optimal_gpu_count,
                        "gpu_ratio_to_optimal": float(result.gpu_count) / float(optimal_gpu_count),
                        **fragment_metrics(result),
                        "preservation_rate": float(
                            preservation["exact_workload_source_preservation"]
                        ),
                        "exact_workload_source_preservation": float(
                            preservation["exact_workload_source_preservation"]
                        ),
                        "preserved_placements": int(
                            preservation["preserved_placements_mapped"]
                        ),
                        "source_instances": int(preservation["source_instances"]),
                        "target_instances": int(preservation["target_instances"]),
                        "partition_similarity": float(sim["partition_similarity"]),
                        "target_planning_sec": float(target_sec),
                        "stage3_preview_sec": float(stage3_sec),
                        "total_planning_sec": float(target_sec + stage3_sec),
                        "stage1_status": ours.milp.get("status") if method == "ours" else "N/A",
                        "stage2_status": (
                            ours.state.metadata.get("build_metrics", {}).get("solver_status")
                            if method == "ours"
                            else "N/A"
                        ),
                    }
                )
                action_rows.append(
                    {
                        "repeat": int(repeat),
                        "transition": transition_id,
                        "change": change,
                        "method": method,
                        "target_gpu_count": int(result.gpu_count),
                        "reached_target": True,
                        **pq.slicewise_paper_action_counts(plan.get("executed_actions", [])),
                    }
                )
            write_csv(out / "summary.csv", rows)
            write_csv(out / "stage3_actions.csv", action_rows)
            write_run_config(out / "run_config.json", run_config)
            print("DONE", transition_id, repeat, flush=True)

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "summary.csv", rows)
    write_csv(out / "stage3_actions.csv", action_rows)
    write_run_config(out / "run_config.json", run_config)
    (RESULT_ROOT / "latest_path.txt").write_text(str(out) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

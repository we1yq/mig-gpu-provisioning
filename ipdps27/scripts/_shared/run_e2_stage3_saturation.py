"""E2: fixed-target Stage-3 saturation and adversarial-layout experiments."""
from __future__ import annotations

import copy
import hashlib
import json
import pickle
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT.parents[1] / "algorithms"), str(ROOT.parents[1] / "algorithms/slicewise")]

import run_sections_4_4_4_5 as shared  # noqa: E402
from migrant_core.state import ClusterState, GPUState, MigInstance  # noqa: E402
from migrant_core.transition_planner import effect_aware_dag  # noqa: E402
from stage3_strategy_ablation import physical_peak  # noqa: E402
import rerun_paths as rp

TRACE = rp.results("trace", "results/section4_3_peak_trace_20260925") / "30min/run/targets"
OUT = rp.results("e2", "results/e2_stage3_saturation_20260927")
FRACTIONS = (0.25, 0.50, 0.75, 1.00)
SEEDS = tuple(range(20))
ADVERSARIAL_GPUS = 16
ADVERSARIAL_HARD_GPUS = 2


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT.parent, text=True).strip()


def active_count(state: ClusterState) -> int:
    return len(state.real_gpus())


def capped_source(state: ClusterState, capacity: int, tag: str) -> ClusterState:
    """Expose exactly capacity-source observed free devices to Stage 3."""
    out = copy.deepcopy(state)
    source_count = active_count(out)
    if capacity < source_count:
        raise ValueError(f"capacity {capacity} is below source occupancy {source_count}")
    out.metadata = copy.deepcopy(out.metadata)
    out.metadata["source"] = "go-cluster-state-manager-e2-saturation"
    out.metadata["free_physical_gpu_pool"] = [
        f"E2-{tag}-FREE-{idx}" for idx in range(capacity - source_count)
    ]
    out.metadata["free_physical_gpu_pool_policy"] = "lifo"
    return out


def plan_metrics(plan: dict, source_gpu: int, target_gpu: int, weights, routes) -> dict:
    actions = plan["executed_actions"]
    decisions = plan["final_plan"]["candidate_decisions"]
    modes = Counter(
        row.get("chosenMode")
        for row in decisions
        if row.get("type") == "reconfiguration"
    )
    peak, _, _ = physical_peak(plan, weights, routes)
    temporary_actions = [a for a in actions if bool(a.get("temporaryCapacity"))]
    temporary_gpu_ids = {
        str(a.get("physical_gpu_id"))
        for a in temporary_actions
        if a.get("physical_gpu_id") is not None
    }
    audit = shared.audit_capacity_guards(plan)
    return {
        "plan_found": bool(plan.get("reached_target")),
        "peak_physical_gpu": int(peak),
        "temporary_gpu_count": max(0, int(peak) - max(source_gpu, target_gpu)),
        "temporary_replica_count": sum(
            a.get("type") == "place_instance" for a in temporary_actions
        ),
        "temporary_replica_gpu_count": len(temporary_gpu_ids),
        "partial_count": int(modes["partial_reconfiguration"]),
        "in_place_count": int(modes["in_place_reconfiguration"]),
        "bridge_count": int(modes["bridge_reconfiguration"]),
        "capacity_guard_violations": int(audit["unguarded_action_count"]),
        "primitive_actions": len(actions),
    }


def run_plan(source, target, source_demand, target_demand, workloads, policy, name):
    return effect_aware_dag.run(
        source_state=source,
        target_state=copy.deepcopy(target),
        src_arrival=source_demand,
        tgt_arrival=target_demand,
        workload_names=workloads,
        reconfiguration_policy=policy,
        transition_demand_policy="min",
        stage_name=name,
    )


def run_trace_saturation(weights, routes) -> list[dict]:
    rows = []
    plans = OUT / "plans/saturation"
    plans.mkdir(parents=True, exist_ok=True)
    for round_idx in range(2, 49):
        case = f"R{round_idx}"
        path = TRACE / f"{case}.pkl"
        payload = pickle.loads(path.read_bytes())
        source = payload["source_state"]
        target = payload["ours"].state
        source_gpu = active_count(source)
        target_gpu = payload["ours"].result.gpu_count
        base_capacity = max(source_gpu, target_gpu)
        for extra in (0, 1):
            cap = base_capacity + extra
            row = {
                "case": case,
                "capacity_policy": "N" if extra == 0 else "N+1",
                "cluster_gpu_cap": cap,
                "source_gpu": source_gpu,
                "target_gpu": target_gpu,
                "input_sha256": sha256(path),
                "plan_found": False,
                "error": "",
            }
            try:
                plan = run_plan(
                    capped_source(source, cap, f"{case}-{extra}"),
                    target,
                    payload["source_demand"],
                    payload["target_demand"],
                    shared.pq.WORKLOADS,
                    "greedy",
                    f"e2_saturation_{case}_{extra}",
                )
                row.update(plan_metrics(plan, source_gpu, target_gpu, weights, routes))
                if row["peak_physical_gpu"] > cap:
                    raise AssertionError("physical peak exceeds imposed cluster cap")
                if row["capacity_guard_violations"]:
                    raise AssertionError("capacity guard audit failed")
                (plans / f"{case}_{row['capacity_policy']}.pkl").write_bytes(
                    pickle.dumps(plan, protocol=pickle.HIGHEST_PROTOCOL)
                )
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
            pd.DataFrame(rows).to_csv(OUT / "saturation_results.csv", index=False)
            print("saturation", case, row["capacity_policy"], row["plan_found"], row["error"], flush=True)
    return rows


def inst(start: int, end: int, profile: str, workload: str, mu: float) -> MigInstance:
    return MigInstance(start, end, profile, workload, 1, mu)


def adversarial_states(fraction: float, seed: int) -> tuple[ClusterState, ClusterState, dict, list, list]:
    """Mix partial-safe changes with two tight changes requiring a spare GPU."""
    rng = random.Random(seed)
    changed_count = int(round(ADVERSARIAL_GPUS * fraction))
    changed = set(rng.sample(range(ADVERSARIAL_GPUS), changed_count))
    hard = {0, 1}
    source_gpus = []
    target_gpus = []
    demand = {"shared_aux": 1.0}
    for gpu_id in range(ADVERSARIAL_GPUS):
        if gpu_id in hard:
            workload = f"tight_{gpu_id}"
            source_gpu = GPUState(gpu_id, instances=[inst(0, 7, "7g", workload, 1.0)])
            if gpu_id in changed:
                target_gpu = GPUState(
                    gpu_id,
                    instances=[
                        inst(0, 4, "4g", workload, 0.5),
                        inst(4, 7, "3g", workload, 0.5),
                    ],
                )
            else:
                target_gpu = copy.deepcopy(source_gpu)
            demand[workload] = 1.0
        else:
            workload = f"stable_{gpu_id}"
            source_gpu = GPUState(
                gpu_id,
                instances=[
                    inst(0, 4, "4g", workload, 1.0),
                    inst(4, 7, "3g", "shared_aux", 1.0),
                ],
            )
            if gpu_id in changed:
                target_gpu = GPUState(
                    gpu_id,
                    instances=[
                        inst(0, 4, "4g", workload, 1.0),
                        inst(4, 6, "2g", "shared_aux", 0.6),
                        inst(6, 7, "1g", "shared_aux", 0.4),
                    ],
                )
            else:
                target_gpu = copy.deepcopy(source_gpu)
            demand[workload] = 1.0
        source_gpus.append(source_gpu)
        target_gpus.append(target_gpu)
    metadata = {
        "source": "go-cluster-state-manager-e2-adversarial",
        "physical_id_map": {gpu_id: f"E2-ADV-GPU-{gpu_id}" for gpu_id in range(ADVERSARIAL_GPUS)},
        "free_physical_gpu_pool": [],
        "free_physical_gpu_pool_policy": "lifo",
        "next_physical_idx": ADVERSARIAL_GPUS,
    }
    return (
        ClusterState(gpus=source_gpus, metadata=metadata),
        ClusterState(gpus=target_gpus),
        demand,
        sorted(changed),
        sorted(changed & hard),
    )


def run_adversarial(weights, routes) -> list[dict]:
    rows = []
    plans = OUT / "plans/adversarial"
    plans.mkdir(parents=True, exist_ok=True)
    for fraction in FRACTIONS:
        for seed in SEEDS:
            source, target, demand, changed, changed_hard = adversarial_states(fraction, seed)
            for method, policy in (("SliceWise", "greedy"), ("Bridge-only", "bridge_only")):
                row = {
                    "method": method,
                    "fraction_changed": fraction,
                    "seed": seed,
                    "cluster_gpu_cap": ADVERSARIAL_GPUS,
                    "source_gpu": ADVERSARIAL_GPUS,
                    "target_gpu": ADVERSARIAL_GPUS,
                    "changed_gpu_count": len(changed),
                    "changed_hard_gpu_count": len(changed_hard),
                    "changed_gpu_ids": json.dumps(changed),
                    "plan_found": False,
                    "error": "",
                }
                try:
                    plan = run_plan(
                        copy.deepcopy(source),
                        target,
                        demand,
                        demand,
                        sorted(demand),
                        policy,
                        f"e2_adversarial_f{fraction}_s{seed}_{method}",
                    )
                    row.update(plan_metrics(plan, ADVERSARIAL_GPUS, ADVERSARIAL_GPUS, weights, routes))
                    if row["peak_physical_gpu"] > ADVERSARIAL_GPUS:
                        raise AssertionError("physical peak exceeds zero-spare cap")
                    if row["capacity_guard_violations"]:
                        raise AssertionError("capacity guard audit failed")
                    (plans / f"f{int(fraction*100)}_s{seed}_{method}.pkl").write_bytes(
                        pickle.dumps(plan, protocol=pickle.HIGHEST_PROTOCOL)
                    )
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                rows.append(row)
                pd.DataFrame(rows).to_csv(OUT / "adversarial_results.csv", index=False)
                print("adversarial", fraction, seed, method, row["plan_found"], flush=True)
    return rows


def existing_inventory() -> pd.DataFrame:
    controlled = pd.read_csv(rp.results("transition_audit", "results/final_offline_20260924/transition_audit") / "summary.csv")
    controlled = controlled[(controlled.section == 4.2) & (controlled.method == "ours")]
    trace = pd.read_csv(rp.results("trace_refresh", "results/trace_refresh_20260925") / "audit/summary.csv")
    trace = trace[trace.method == "ours"]
    scale = pd.read_csv(rp.results("4.7", "results/final_offline_20260924/4.7") / "results.csv")
    live = pd.read_csv(
        ROOT.parent
        / "k8s-extension-go/experiments/three-gpu-live-20260926/cluster_results/"
        "success_r01_r12_20260926/round_summary.csv"
    )
    rows = [
        {"scope": "controlled T0-T5 x3", "attempted": int(controlled.samples.sum()),
         "found": int(controlled.reached.sum())},
        {"scope": "30-min chained R1-R48", "attempted": int(trace.loc[trace.window == "30min", "cases"].sum()),
         "found": int(trace.loc[trace.window == "30min", "reached"].sum())},
        {"scope": "60-min chained R1-R24", "attempted": int(trace.loc[trace.window == "60min", "cases"].sum()),
         "found": int(trace.loc[trace.window == "60min", "reached"].sum())},
        {"scope": "scalability D1-D3 x3", "attempted": len(scale),
         "found": int(scale.reached_target.sum())},
        {"scope": "three-GPU testbed R1-R12", "attempted": len(live),
         "found": int(live.reached_target.sum())},
    ]
    result = pd.DataFrame(rows)
    result["failed"] = result.attempted - result.found
    result.to_csv(OUT / "existing_failure_inventory.csv", index=False)
    return result


def aggregate(saturation: list[dict], adversarial: list[dict]) -> None:
    sat = pd.DataFrame(saturation)
    adv = pd.DataFrame(adversarial)
    sat_summary = sat.groupby("capacity_policy", as_index=False).agg(
        attempted=("case", "size"),
        found=("plan_found", "sum"),
        mean_temporary_gpu=("temporary_gpu_count", "mean"),
        max_temporary_gpu=("temporary_gpu_count", "max"),
        partial=("partial_count", "sum"),
        in_place=("in_place_count", "sum"),
        bridge=("bridge_count", "sum"),
        temporary_replicas=("temporary_replica_count", "sum"),
    )
    sat_summary["failed"] = sat_summary.attempted - sat_summary.found
    sat_summary["failure_rate"] = sat_summary.failed / sat_summary.attempted
    sat_summary.to_csv(OUT / "saturation_summary.csv", index=False)

    adv_summary = adv.groupby(["method", "fraction_changed"], as_index=False).agg(
        attempted=("seed", "size"),
        found=("plan_found", "sum"),
        mean_temporary_gpu=("temporary_gpu_count", "mean"),
        max_temporary_gpu=("temporary_gpu_count", "max"),
        mean_changed_hard_gpu=("changed_hard_gpu_count", "mean"),
    )
    adv_summary["failed"] = adv_summary.attempted - adv_summary.found
    adv_summary["failure_rate"] = adv_summary.failed / adv_summary.attempted
    adv_summary.to_csv(OUT / "adversarial_summary.csv", index=False)


def main() -> None:
    shared.extend_mock_physical_id_pool()
    OUT.mkdir(parents=True, exist_ok=True)
    weights, routes, _ = shared.empirical_action_weights()
    inventory = existing_inventory()
    saturation = run_trace_saturation(weights, routes)
    adversarial = run_adversarial(weights, routes)
    aggregate(saturation, adversarial)
    protocol = {
        "planner_commit": git_commit(),
        "planner_module": str(Path(effect_aware_dag.__file__).resolve()),
        "planner_sha256": sha256(Path(effect_aware_dag.__file__)),
        "trace_inputs": str(TRACE),
        "trace_rounds": "R2-R48; R1 is empty-source initialization and is excluded",
        "saturation_caps": ["N=max(source GPUs,target GPUs)", "N+1"],
        "adversarial": {
            "gpu_count": ADVERSARIAL_GPUS,
            "hard_gpu_count": ADVERSARIAL_HARD_GPUS,
            "fractions": FRACTIONS,
            "seeds": SEEDS,
            "cap": "N (zero spare devices)",
            "construction": "14 partial-safe 4g+3g to 4g+2g+1g GPUs and two tight 7g to 4g+3g GPUs",
        },
        "existing_inventory_total": {
            "attempted": int(inventory.attempted.sum()),
            "found": int(inventory.found.sum()),
        },
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    main()

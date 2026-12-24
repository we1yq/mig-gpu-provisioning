"""Stage-3 2x2 factorial on the frozen 30-minute, 48-round trace."""
from __future__ import annotations

import copy
import hashlib
import json
import pickle
from collections import Counter
from pathlib import Path

import pandas as pd
import run_sections_4_4_4_5 as shared
from industrial_transition_probe import allocation_to_state
from stage3_strategy_ablation import physical_peak
from trace_refresh_common import OUT, TRACE, solver_lock

ROOT = Path(__file__).resolve().parent
INPUT = TRACE / "30min" / "run" / "targets"
AUDIT = OUT / "audit" / "30min" / "plans"
DEST = OUT / "factorial"
VARIANTS = [("SW", "greedy", True), ("SW-Reuse", "greedy", False),
            ("Bridge-only", "bridge_only", True),
            ("Bridge-only-Reuse", "bridge_only", False)]


def signature(plan):
    fields = ["actionKey", "type", "gpu_id", "slot", "slots", "workload", "batch",
              "temporaryCapacity", "consumesCapacity", "producesCapacity", "capacityGate"]
    return {a["actionKey"]: {k: a[k] for k in fields if k in a}
            for a in plan["executed_actions"]}


def one(case, path, method, policy, reuse, weights, routes):
    payload = pickle.loads(path.read_bytes())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    row = dict(case=case, group="chained", method=method, source_gpu="", target_gpu="",
               input_sha256=digest, valid=False, reached_target=False, error="")
    plan_path = DEST / "plans" / f"{case}_{method}.pkl"
    try:
        if method == "SW":
            plan_path = AUDIT / f"{case}_ours.pkl"
            if not plan_path.exists():
                raise FileNotFoundError(f"saved SW audit plan unavailable: {plan_path}")
            plan = pickle.loads(plan_path.read_bytes())
        else:
            with solver_lock():
                src = (payload["source_state"] if payload["source_state"] is not None
                       else allocation_to_state(payload["sources"]["ours"]))
                plan = shared.pq.effect_aware_dag.run(
                    source_state=copy.deepcopy(src),
                    target_state=copy.deepcopy(payload["ours"].state),
                    src_arrival=payload["source_demand"], tgt_arrival=payload["target_demand"],
                    workload_names=shared.pq.WORKLOADS, reconfiguration_policy=policy,
                    reuse_released_devices=reuse, stage_name=f"trace_refresh_{case}_{method}")
                plan_path.parent.mkdir(parents=True, exist_ok=True)
                plan_path.write_bytes(pickle.dumps(plan, protocol=pickle.HIGHEST_PROTOCOL))
        row["source_plan"] = str(plan_path)
        row["reached_target"] = bool(plan.get("reached_target"))
        row["source_gpu"] = payload["sources"]["ours"].gpu_count
        row["target_gpu"] = payload["ours"].result.gpu_count
        if not row["reached_target"]:
            raise ValueError("plan did not reach target")
        with solver_lock():
            audit = shared.audit_capacity_guards(plan)
        actions = plan["executed_actions"]
        allocations = [a for a in actions if a["type"] == "allocate_gpu"]
        peak, cp, timeline = physical_peak(plan, weights, routes)
        if timeline[-1]["occupied"] != row["target_gpu"]:
            raise AssertionError("final occupied physical GPUs differ from target")
        decisions = plan["final_plan"]["candidate_decisions"]
        modes = Counter(d["chosenMode"] for d in decisions if d.get("type") == "reconfiguration")
        reused = sum(bool(a.get("physicalGpuEffect", {}).get("reuseDependencyActionKey"))
                     for a in allocations)
        if not reuse:
            if reused:
                raise AssertionError(f"reuse disabled but observed {reused} reuse allocations")
            ids = [a["physical_gpu_id"] for a in allocations]
            if len(ids) != len(set(ids)):
                raise AssertionError("reuse disabled but an acquired physical ID repeated")
        row.update(peak_physical_gpu=peak,
                   headroom=max(0, peak-max(row["source_gpu"], row["target_gpu"])),
                   acquisitions=len(allocations), reuses=reused,
                   distinct_physical_devices=len(set(plan["initial_runtime_state"].metadata.get(
                       "physical_id_map", {}).values()) | {a["physical_gpu_id"] for a in allocations}),
                   drain_count=sum(a["type"] == "wait_instance_drain" for a in actions),
                   drained_placement_count=len({(a.get("physical_gpu_id"), str(a.get("slot")),
                                                 a.get("workload"), a.get("batch"))
                                                for a in actions if a["type"] == "wait_instance_drain"}),
                   primitive_actions=len(actions),
                   abstract_actions=shared.pq.slicewise_paper_action_counts(actions)["total_abstract_actions"],
                   partial_choices=modes["partial_reconfiguration"],
                   inplace_choices=modes["in_place_reconfiguration"],
                   bridge_choices=modes["bridge_reconfiguration"],
                   cp_seconds_uncalibrated=cp,
                   dag_valid=True, capacity_guard_violations=audit["unguarded_action_count"],
                   valid=(audit["unguarded_action_count"] == 0), action_capacity_signature=signature(plan))
        if policy == "bridge_only" and (row["partial_choices"] or row["inplace_choices"]):
            raise AssertionError("bridge-only strategy selected a non-bridge mode")
        (DEST / "plans" / f"{case}_{method}_occupancy.json").write_text(json.dumps(timeline, indent=2))
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def main():
    shared.extend_mock_physical_id_pool()
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "plans").mkdir(exist_ok=True)
    weights, routes, _ = shared.empirical_action_weights()
    rows = []
    cumulative_guard_violations = {method: 0 for method, _, _ in VARIANTS}
    for n in range(1, 49):
        case = f"R{n}"
        path = INPUT / f"{case}.pkl"
        payload = pickle.loads(path.read_bytes())
        pair_signatures = {}
        for method, policy, reuse in VARIANTS:
            row = one(case, path, method, policy, reuse, weights, routes)
            count = row.get("capacity_guard_violations", 0)
            if isinstance(count, (int, float)):
                cumulative_guard_violations[method] += count
                row["cumulative_capacity_guard_violations"] = cumulative_guard_violations[method]
            if "action_capacity_signature" in row:
                sig = row.pop("action_capacity_signature")
                if policy in pair_signatures and pair_signatures[policy] != sig:
                    row.update(valid=False, error="reuse ablation changed action/capacity signature")
                else:
                    pair_signatures[policy] = sig
            rows.append(row)
            pd.DataFrame(rows).to_csv(DEST / "results.csv", index=False)
            print(case, method, row["valid"], row["error"], flush=True)
    pd.DataFrame(rows).to_csv(DEST / "results.csv", index=False)
    validation = dict(targets=48, records=len(rows), expected_records=192,
        saved_SW_cache=str(AUDIT), complete=(len(rows) == 192 and all(r["valid"] for r in rows)),
        paired_action_capacity_signatures=True,
        note="SW rows use the exact saved audit plan dict; missing cache is recorded as a failure.")
    (DEST / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")


if __name__ == "__main__":
    main()

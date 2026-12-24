"""E2 follow-up: required headroom for Bridge-only without device reuse."""
from __future__ import annotations

import argparse
import copy
import json
import pickle
from pathlib import Path

import pandas as pd

import run_e2_required_headroom_20260929 as reuse_run
import rerun_paths as rp

ROOT = Path(__file__).resolve().parent
OUT = rp.results("e2_required_headroom_no_reuse", "results/e2_required_headroom_no_reuse_20260929")
MAX_EXTRA_DEFAULT = 16
METHOD = "Bridge-only-Reuse"
POLICY = "bridge_only"
REUSE_RELEASED_DEVICES = False


def attempt(source, target, demand, changed, changed_hard, fraction, seed, extra, weights, routes):
    n = reuse_run.original.ADVERSARIAL_GPUS
    cap = n + extra
    row = {
        "method": METHOD,
        "fraction_changed": fraction,
        "seed": seed,
        "extra_gpus": extra,
        "cluster_gpu_cap": cap,
        "source_gpu": n,
        "target_gpu": n,
        "changed_gpu_count": len(changed),
        "changed_hard_gpu_count": len(changed_hard),
        "changed_gpu_ids": json.dumps(changed),
        "plan_found": False,
        "safe_success": False,
        "reuse_count": "",
        "error": "",
    }
    plan = None
    try:
        plan = reuse_run.original.effect_aware_dag.run(
            source_state=reuse_run.original.capped_source(
                copy.deepcopy(source), cap, f"no-reuse-f{fraction}-s{seed}-{extra}"
            ),
            target_state=target,
            src_arrival=demand,
            tgt_arrival=demand,
            workload_names=sorted(demand),
            reconfiguration_policy=POLICY,
            transition_demand_policy="min",
            reuse_released_devices=REUSE_RELEASED_DEVICES,
            stage_name=f"e2_required_headroom_no_reuse_f{fraction}_s{seed}_nplus{extra}",
        )
        metrics = reuse_run.original.plan_metrics(plan, n, n, weights, routes)
        row.update(metrics)
        allocations = [a for a in plan["executed_actions"] if a["type"] == "allocate_gpu"]
        allocation_ids = [a.get("physical_gpu_id") for a in allocations]
        reuse_count = sum(
            bool(a.get("physicalGpuEffect", {}).get("reuseDependencyActionKey"))
            for a in allocations
        )
        row["reuse_count"] = int(reuse_count)
        if reuse_count or len(allocation_ids) != len(set(allocation_ids)):
            raise AssertionError("reuse-disabled plan reused a released physical GPU")
        safe = (
            bool(row["plan_found"])
            and int(row["peak_physical_gpu"]) <= cap
            and int(row["capacity_guard_violations"]) == 0
        )
        row["safe_success"] = safe
        if not safe:
            row["error"] = "plan did not satisfy safe-success checks"
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row, plan


def run(max_extra: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if max_extra < 16:
        raise ValueError("max_extra must be at least 16 for the requested bound")
    reuse_run.original.shared.extend_mock_physical_id_pool()
    OUT.mkdir(parents=True, exist_ok=True)
    plans_dir = OUT / "plans"
    plans_dir.mkdir(parents=True, exist_ok=True)
    weights, routes, _ = reuse_run.original.shared.empirical_action_weights()
    attempts = []
    cases = []

    for fraction in reuse_run.original.FRACTIONS:
        for seed in reuse_run.original.SEEDS:
            source, target, demand, changed, changed_hard = reuse_run.original.adversarial_states(
                fraction, seed
            )
            case_attempts = []
            first_success = None
            for extra in range(max_extra + 1):
                row, plan = attempt(
                    source, target, demand, changed, changed_hard,
                    fraction, seed, extra, weights, routes
                )
                attempts.append(row)
                case_attempts.append(row)
                pd.DataFrame(attempts).to_csv(OUT / "headroom_attempts.csv", index=False)
                print("no-reuse", fraction, seed, f"N+{extra}", row["safe_success"], row["error"], flush=True)
                if row["safe_success"]:
                    first_success = row
                    plan_path = plans_dir / f"f{int(fraction * 100)}_s{seed}_Nplus{extra}.pkl"
                    plan_path.write_bytes(pickle.dumps(plan, protocol=pickle.HIGHEST_PROTOCOL))
                    break

            cases.append({
                "method": METHOD,
                "fraction_changed": fraction,
                "seed": seed,
                "source_gpu": reuse_run.original.ADVERSARIAL_GPUS,
                "target_gpu": reuse_run.original.ADVERSARIAL_GPUS,
                "changed_gpu_count": len(changed),
                "changed_hard_gpu_count": len(changed_hard),
                "changed_gpu_ids": json.dumps(changed),
                "attempted_caps": len(case_attempts),
                "required_extra_gpus": None if first_success is None else int(first_success["extra_gpus"]),
                "success_cap": None if first_success is None else int(first_success["cluster_gpu_cap"]),
                "failed_at_N": not bool(case_attempts[0]["safe_success"]),
                "failed_at_upper_bound": first_success is None,
                "upper_bound_extra_gpus": max_extra,
                "last_error": case_attempts[-1]["error"],
            })

    attempts_df = pd.DataFrame(attempts)
    cases_df = pd.DataFrame(cases)
    attempts_df.to_csv(OUT / "headroom_attempts.csv", index=False)
    cases_df.to_csv(OUT / "required_headroom.csv", index=False)
    summary = cases_df.groupby(["method", "fraction_changed"], as_index=False).agg(
        cases=("seed", "size"),
        found_by_upper_bound=("required_extra_gpus", lambda s: int(s.notna().sum())),
        required_extra_gpus_mean=("required_extra_gpus", "mean"),
        required_extra_gpus_max=("required_extra_gpus", "max"),
        failed_at_N=("failed_at_N", "sum"),
        failed_at_upper_bound=("failed_at_upper_bound", "sum"),
    )
    summary["upper_bound_extra_gpus"] = max_extra
    summary.to_csv(OUT / "required_headroom_summary.csv", index=False)
    return cases_df, summary


def write_protocol(max_extra: int) -> None:
    planner_path = Path(reuse_run.original.effect_aware_dag.__file__).resolve()
    source_protocol = reuse_run.original.OUT / "protocol.json"
    protocol = {
        "planner_commit": reuse_run.git_commit(),
        "planner_module": str(planner_path),
        "planner_sha256": reuse_run.sha256(planner_path),
        "source_protocol": str(source_protocol),
        "source_protocol_sha256": reuse_run.sha256(source_protocol),
        "construction": {
            "gpu_count": reuse_run.original.ADVERSARIAL_GPUS,
            "hard_gpu_count": reuse_run.original.ADVERSARIAL_HARD_GPUS,
            "fractions": reuse_run.original.FRACTIONS,
            "seeds": reuse_run.original.SEEDS,
            "method": METHOD,
            "reconfiguration_policy": POLICY,
            "reuse_released_devices": REUSE_RELEASED_DEVICES,
            "source_target": "unchanged from run_e2_stage3_saturation.py",
        },
        "headroom_sweep": {
            "base_cap": "N=max(source GPUs,target GPUs)=16",
            "extra_caps": list(range(max_extra + 1)),
            "upper_bound": f"N+{max_extra}",
            "safe_success": "reached_target and peak_physical_gpu <= cap and capacity_guard_violations == 0",
            "required_extra_gpus": "first extra cap with safe_success; N successes are recorded as 0",
        },
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-extra", type=int, default=MAX_EXTRA_DEFAULT)
    args = parser.parse_args()
    run(args.max_extra)
    write_protocol(args.max_extra)


if __name__ == "__main__":
    main()

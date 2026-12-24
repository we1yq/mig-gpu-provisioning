"""E2 follow-up: find the first safe GPU cap for every adversarial case.

This deliberately reuses the source/target construction and deterministic seeds
from ``run_e2_stage3_saturation.py``.  Only the visible physical-GPU pool is
changed, increasing from N=max(source GPUs, target GPUs) through N+4.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import pickle
import subprocess
from pathlib import Path

import pandas as pd

import run_e2_stage3_saturation as original
import rerun_paths as rp

ROOT = Path(__file__).resolve().parent
OUT = rp.results("e2_required_headroom", "results/e2_required_headroom_20260929")
MAX_EXTRA_DEFAULT = 4
METHODS = (("SliceWise", "greedy"), ("Bridge-only", "bridge_only"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT.parent, text=True
    ).strip()


def attempt(
    source,
    target,
    demand,
    changed,
    changed_hard,
    fraction: float,
    seed: int,
    method: str,
    policy: str,
    extra: int,
    weights,
    routes,
) -> tuple[dict, dict | None]:
    n = original.ADVERSARIAL_GPUS
    cap = n + extra
    row = {
        "method": method,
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
        "error": "",
    }
    plan = None
    try:
        plan = original.run_plan(
            original.capped_source(
                copy.deepcopy(source), cap, f"headroom-f{fraction}-s{seed}-{method}-{extra}"
            ),
            target,
            demand,
            demand,
            sorted(demand),
            policy,
            f"e2_required_headroom_f{fraction}_s{seed}_{method}_nplus{extra}",
        )
        metrics = original.plan_metrics(plan, n, n, weights, routes)
        row.update(metrics)
        safe = (
            bool(row["plan_found"])
            and int(row["peak_physical_gpu"]) <= cap
            and int(row["capacity_guard_violations"]) == 0
        )
        row["safe_success"] = safe
        if not safe and not row["error"]:
            row["error"] = "plan did not satisfy safe-success checks"
    except Exception as exc:  # Keep the complete cap sweep auditable.
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row, plan


def run(max_extra: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if max_extra < 1:
        raise ValueError("max_extra must be at least 1")
    original.shared.extend_mock_physical_id_pool()
    OUT.mkdir(parents=True, exist_ok=True)
    plans_dir = OUT / "plans"
    plans_dir.mkdir(parents=True, exist_ok=True)
    weights, routes, _ = original.shared.empirical_action_weights()
    attempts: list[dict] = []
    cases: list[dict] = []

    for fraction in original.FRACTIONS:
        for seed in original.SEEDS:
            source, target, demand, changed, changed_hard = original.adversarial_states(
                fraction, seed
            )
            for method, policy in METHODS:
                case_attempts = []
                first_success = None
                for extra in range(max_extra + 1):
                    row, plan = attempt(
                        source,
                        target,
                        demand,
                        changed,
                        changed_hard,
                        fraction,
                        seed,
                        method,
                        policy,
                        extra,
                        weights,
                        routes,
                    )
                    attempts.append(row)
                    case_attempts.append(row)
                    pd.DataFrame(attempts).to_csv(OUT / "headroom_attempts.csv", index=False)
                    print(
                        "headroom",
                        fraction,
                        seed,
                        method,
                        f"N+{extra}",
                        row["safe_success"],
                        row["error"],
                        flush=True,
                    )
                    if row["safe_success"]:
                        first_success = row
                        plan_path = (
                            plans_dir
                            / f"f{int(fraction * 100)}_s{seed}_{method}_Nplus{extra}.pkl"
                        )
                        plan_path.write_bytes(pickle.dumps(plan, protocol=pickle.HIGHEST_PROTOCOL))
                        break

                if first_success is None:
                    required_extra = None
                    success_cap = None
                else:
                    required_extra = int(first_success["extra_gpus"])
                    success_cap = int(first_success["cluster_gpu_cap"])
                cases.append(
                    {
                        "method": method,
                        "fraction_changed": fraction,
                        "seed": seed,
                        "source_gpu": original.ADVERSARIAL_GPUS,
                        "target_gpu": original.ADVERSARIAL_GPUS,
                        "changed_gpu_count": len(changed),
                        "changed_hard_gpu_count": len(changed_hard),
                        "changed_gpu_ids": json.dumps(changed),
                        "attempted_caps": len(case_attempts),
                        "required_extra_gpus": required_extra,
                        "success_cap": success_cap,
                        "failed_at_N": not bool(case_attempts[0]["safe_success"]),
                        "failed_at_upper_bound": first_success is None,
                        "upper_bound_extra_gpus": max_extra,
                        "last_error": case_attempts[-1]["error"],
                    }
                )

    attempts_df = pd.DataFrame(attempts)
    cases_df = pd.DataFrame(cases)
    attempts_df.to_csv(OUT / "headroom_attempts.csv", index=False)
    cases_df.to_csv(OUT / "required_headroom.csv", index=False)

    summary = (
        cases_df.groupby(["method", "fraction_changed"], as_index=False)
        .agg(
            cases=("seed", "size"),
            found_by_upper_bound=("required_extra_gpus", lambda s: int(s.notna().sum())),
            required_extra_gpus_mean=("required_extra_gpus", "mean"),
            required_extra_gpus_max=("required_extra_gpus", "max"),
            failed_at_N=("failed_at_N", "sum"),
            failed_at_upper_bound=("failed_at_upper_bound", "sum"),
        )
    )
    summary["upper_bound_extra_gpus"] = max_extra
    summary.to_csv(OUT / "required_headroom_summary.csv", index=False)
    return cases_df, summary


def write_protocol(max_extra: int) -> None:
    planner_path = Path(original.effect_aware_dag.__file__).resolve()
    original_protocol = original.OUT / "protocol.json"
    protocol = {
        "planner_commit": git_commit(),
        "planner_module": str(planner_path),
        "planner_sha256": sha256(planner_path),
        "source_protocol": str(original_protocol),
        "source_protocol_sha256": sha256(original_protocol),
        "construction": {
            "gpu_count": original.ADVERSARIAL_GPUS,
            "hard_gpu_count": original.ADVERSARIAL_HARD_GPUS,
            "fractions": original.FRACTIONS,
            "seeds": original.SEEDS,
            "methods": [name for name, _ in METHODS],
            "policies": {name: policy for name, policy in METHODS},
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

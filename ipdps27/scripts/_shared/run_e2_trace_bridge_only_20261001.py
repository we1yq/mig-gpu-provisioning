"""E2 follow-up (2026-10-01): Bridge-only on the 30-min trace with a capped device pool.

Table V reports the 30-min trace for SliceWise only.  This run adds Bridge-only
on the same 47 transitions (R2-R48; R1 is the empty-source initialization),
with the trace inputs, source capping and plan checks of
run_e2_stage3_saturation.py, and the cap sweep of
run_e2_required_headroom_20260929.py: the visible pool starts at
N = max(source GPUs, target GPUs) and grows to N + MAX_EXTRA until a safe plan
(plan found, physical peak <= cap, no unguarded action) exists.  SliceWise is
run the same way as a check against the existing Table V row.
"""
from __future__ import annotations

import copy
import json
import pickle
from pathlib import Path

import pandas as pd

import run_e2_stage3_saturation as original
import rerun_paths as rp

OUT = rp.results("e2_trace_bridge_only", "results/e2_trace_bridge_only_20261001")
MAX_EXTRA = 4
METHODS = (("SliceWise", "greedy"), ("Bridge-only", "bridge_only"))


def main() -> None:
    original.shared.extend_mock_physical_id_pool()
    OUT.mkdir(parents=True, exist_ok=True)
    weights, routes, _ = original.shared.empirical_action_weights()
    attempts, cases = [], []
    for round_idx in range(2, 49):
        case = f"R{round_idx}"
        path = original.TRACE / f"{case}.pkl"
        payload = pickle.loads(path.read_bytes())
        source = payload["source_state"]
        target = payload["ours"].state
        source_gpu = original.active_count(source)
        target_gpu = payload["ours"].result.gpu_count
        n = max(source_gpu, target_gpu)
        for method, policy in METHODS:
            first = None
            for extra in range(MAX_EXTRA + 1):
                cap = n + extra
                row = dict(case=case, method=method, extra_gpus=extra, cluster_gpu_cap=cap, source_gpu=source_gpu,
                           target_gpu=target_gpu, input_sha256=original.sha256(path), plan_found=False,
                           safe_success=False, error="")
                try:
                    plan = original.run_plan(original.capped_source(source, cap, f"{case}-{method}-{extra}"),
                                             target, payload["source_demand"], payload["target_demand"],
                                             original.shared.pq.WORKLOADS, policy,
                                             f"e2_trace_{method}_{case}_nplus{extra}")
                    row.update(original.plan_metrics(plan, source_gpu, target_gpu, weights, routes))
                    row["safe_success"] = (bool(row["plan_found"]) and row["peak_physical_gpu"] <= cap
                                           and row["capacity_guard_violations"] == 0)
                    if not row["safe_success"] and not row["error"]:
                        row["error"] = "plan did not satisfy safe-success checks"
                except Exception as exc:  # keep the whole sweep auditable
                    row["error"] = f"{type(exc).__name__}: {exc}"
                attempts.append(row)
                print(case, method, f"N+{extra}", row["safe_success"], row["error"][:80], flush=True)
                if row["safe_success"]:
                    first = row
                    break
            cases.append(dict(case=case, method=method, n=n,
                              failed_at_n=not attempts[-1 - (first["extra_gpus"] if first else MAX_EXTRA)]["safe_success"],
                              required_extra_gpus=first["extra_gpus"] if first else None,
                              temporary_gpu_at_first_safe=first["temporary_gpu_count"] if first else None))
            pd.DataFrame(attempts).to_csv(OUT / "attempts.csv", index=False)
    per_case = pd.DataFrame(cases)
    per_case.to_csv(OUT / "per_case.csv", index=False)
    # Failed at N+1: no safe plan with one spare device.
    at = pd.DataFrame(attempts)
    ok1 = at[at.extra_gpus <= 1].groupby(["case", "method"]).safe_success.any().rename("found_by_n_plus_1")
    per_case = per_case.join(ok1, on=["case", "method"])
    summary = per_case.groupby("method").agg(
        cases=("case", "size"), failed_at_n=("failed_at_n", "sum"),
        failed_at_n_plus_1=("found_by_n_plus_1", lambda s: int((~s).sum())),
        found_by_upper_bound=("required_extra_gpus", lambda s: int(s.notna().sum())),
        required_extra_gpus_mean=("required_extra_gpus", "mean"),
        required_extra_gpus_max=("required_extra_gpus", "max")).reset_index()
    summary.to_csv(OUT / "summary.csv", index=False)
    (OUT / "protocol.json").write_text(json.dumps({
        "trace_inputs": str(original.TRACE), "rounds": "R2-R48", "methods": dict(METHODS),
        "cap": f"N=max(source, target) through N+{MAX_EXTRA}", "safe_success": "plan found, peak <= cap, 0 unguarded",
        "planner_sha256": original.sha256(Path(original.effect_aware_dag.__file__))}, indent=2))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

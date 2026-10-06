"""Stage 1 inputs synced from k8s-extension-go planning/k8s_adapter.py.

conservative_3g_option_dataframe and build_milp_warm_start_from_current_allocation
are copied from the formal planner (commit cf6efae) so the offline pipeline gives
Stage 1 the same option table and Gurobi Start values as the live system.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from migrant_core.state import ClusterState, GPUState
from migrant_core.target_materializer.templates import PROFILE_ORDER, TEMPLATE_K

# SliceWise Stage 1 objective: minimum GPU count, then the L1 distance of the
# (workload, partition size) replica counts to the current allocation
# (logical_delta), then elastic batch headroom, then remaining slots -- the
# k8s planner's order.  exact_pair_carryover + prefer_fewest_slices ("option A")
# was evaluated and not adopted: on the newest_v3 catalog it keeps
# fewer replicas on T0-T5 (40.5% vs 43.8%) and makes more chained edits.
STAGE1_CONTINUITY_OBJECTIVE = "logical_delta"
STAGE1_PREFER_FEWEST_SLICES = False


def conservative_3g_option_dataframe(feasible_option_df):
    """Stage 1 view where a 3g option's mu is min(mu_3g, mu_4g) of the same
    workload and batch: Stage 2 may realise a 3g instance on a 4g slot (no
    3g+3g layout), so Stage 1 capacity must lower-bound either realisation
    for Stage 2's physical capacity check to be feasible whatever it picks."""
    df = feasible_option_df.copy()
    four = {
        (row.workload, int(row.batch)): float(row.mu)
        for row in df.itertuples()
        if str(row.profile) == "4g"
    }
    for idx, row in df.iterrows():
        if str(row["profile"]) == "3g":
            mu4 = four.get((row["workload"], int(row["batch"])))
            if mu4 is not None and mu4 < float(row["mu"]):
                df.at[idx, "mu"] = mu4
    return df


def build_milp_warm_start_from_current_allocation(
    source_state: ClusterState,
    feasible_option_df: Any,
) -> dict[str, Any]:
    """Derive Gurobi Start values from the current allocation."""
    template_capacity_to_idx = {
        tuple(int(capacity[profile]) for profile in PROFILE_ORDER): idx
        for idx, capacity in enumerate(TEMPLATE_K)
    }
    y_sol: Counter[int] = Counter()
    x_sol: Counter[int] = Counter()
    unmatched_instances = []
    template_misses = []

    option_index: dict[tuple[str, str, int], int] = {}
    if hasattr(feasible_option_df, "iterrows"):
        for _, row in feasible_option_df.iterrows():
            key = (str(row["workload"]), str(row["profile"]), int(row["batch"]))
            option_index.setdefault(key, int(row["opt_idx"]))

    for gpu in source_state.real_gpus():
        template_key = _template_capacity_key_for_gpu(gpu)
        if any(template_key):
            template_idx = template_capacity_to_idx.get(template_key)
            if template_idx is not None:
                y_sol[template_idx] += 1
            else:
                template_misses.append(
                    {
                        "gpuId": int(gpu.gpu_id),
                        "templateCapacity": dict(zip(PROFILE_ORDER, template_key)),
                    }
                )
        for inst in gpu.instances:
            if inst.profile == "void" or not inst.workload:
                continue
            key = (str(inst.workload), str(inst.profile), int(inst.batch or 1))
            opt_idx = option_index.get(key)
            if opt_idx is None:
                unmatched_instances.append(
                    {
                        "gpuId": int(gpu.gpu_id),
                        "workload": str(inst.workload),
                        "profile": str(inst.profile),
                        "batch": int(inst.batch or 1),
                    }
                )
                continue
            x_sol[opt_idx] += 1

    return {
        "source": "currentAllocation",
        "x_sol": dict(sorted(x_sol.items())),
        "y_sol": dict(sorted(y_sol.items())),
        "summary": {
            "sourceGpuCount": len(source_state.real_gpus()),
            "xSolCount": sum(x_sol.values()),
            "ySolCount": sum(y_sol.values()),
            "unmatchedInstanceCount": len(unmatched_instances),
            "templateMissCount": len(template_misses),
            "unmatchedInstances": unmatched_instances,
            "templateMisses": template_misses,
        },
    }


def _template_capacity_key_for_gpu(gpu: GPUState) -> tuple[int, ...]:
    counts = Counter({profile: 0 for profile in PROFILE_ORDER})
    for inst in gpu.instances:
        if inst.profile != "void":
            counts[str(inst.profile)] += 1
    return tuple(int(counts[profile]) for profile in PROFILE_ORDER)

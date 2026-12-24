from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from ..physical_ids import ensure_state_metadata
from ..state import ClusterState, GPUState, MigInstance, assert_valid_cluster_state, gpu_map_by_id
from ..target_materializer.global_objective import profile_compatible
from ..target_materializer.templates import PhysicalLayout, fragment_free_physical_layouts


EMPTY_PROFILES = {"void", "unusable"}
PROFILE_ORDER = {"7g": 0, "4g": 1, "3g": 2, "2g": 3, "1g": 4}


@dataclass(frozen=True)
class JointServingOption:
    option_id: int
    workload: str
    profile: str
    batch: int | None
    mu: float


def _status_name(gurobi_status: int, grb: Any) -> str:
    names = {
        grb.OPTIMAL: "OPTIMAL",
        grb.INFEASIBLE: "INFEASIBLE",
        grb.INF_OR_UNBD: "INF_OR_UNBD",
        grb.UNBOUNDED: "UNBOUNDED",
        grb.CUTOFF: "CUTOFF",
        grb.ITERATION_LIMIT: "ITERATION_LIMIT",
        grb.NODE_LIMIT: "NODE_LIMIT",
        grb.TIME_LIMIT: "TIME_LIMIT",
        grb.SOLUTION_LIMIT: "SOLUTION_LIMIT",
        grb.INTERRUPTED: "INTERRUPTED",
        grb.NUMERIC: "NUMERIC",
        grb.SUBOPTIMAL: "SUBOPTIMAL",
    }
    return names.get(int(gurobi_status), str(gurobi_status))


def _safe_mip_gap(model: Any) -> float | None:
    try:
        return float(model.MIPGap)
    except Exception:
        return None


def _options_from_feasible_df(feasible_option_df: Any) -> list[JointServingOption]:
    options: list[JointServingOption] = []
    for idx, row in feasible_option_df.iterrows():
        batch_raw = row.get("batch")
        try:
            batch = int(batch_raw)
        except Exception:
            batch = None
        option = JointServingOption(
            option_id=int(idx),
            workload=str(row["workload"]),
            profile=str(row["profile"]),
            batch=batch,
            mu=float(row["mu"]),
        )
        options.append(option)
    return sorted(
        options,
        key=lambda item: (
            item.workload,
            PROFILE_ORDER.get(item.profile, 99),
            -item.mu,
            item.batch if item.batch is not None else -1,
        ),
    )


def _old_slots(prev_state: ClusterState | None) -> dict[tuple[int, int, int, str], MigInstance]:
    if prev_state is None:
        return {}
    out: dict[tuple[int, int, int, str], MigInstance] = {}
    for gpu in prev_state.real_gpus():
        for inst in gpu.instances:
            if inst.profile in EMPTY_PROFILES:
                continue
            out[(int(gpu.gpu_id), int(inst.start), int(inst.end), str(inst.profile))] = inst
    return out


def _candidate_gpu_ids(prev_state: ClusterState | None, max_gpu_count: int) -> list[int]:
    current_ids = sorted(gpu_map_by_id(prev_state).keys()) if prev_state is not None else []
    next_id = max(current_ids, default=-1) + 1
    if not current_ids:
        new_count = int(max_gpu_count)
    else:
        new_count = max(0, int(max_gpu_count) - len(current_ids))
    new_ids = list(range(next_id, next_id + new_count))
    return current_ids + new_ids


def _selected_slot_option(
    *,
    x: dict[tuple[int, int, int, int], Any],
    options_by_id: dict[int, JointServingOption],
    gpu_id: int,
    layout_id: int,
    slot_idx: int,
) -> JointServingOption | None:
    for (gid, lid, sid, option_id), var in x.items():
        if gid == gpu_id and lid == layout_id and sid == slot_idx and var.X > 0.5:
            return options_by_id[option_id]
    return None


def solve_joint_stage1_stage2_milp(
    *,
    scenario_id: str,
    demand: dict[str, float],
    feasible_option_df: Any,
    prev_state: ClusterState | None,
    max_gpu_count: int,
    fix_gpu_count: bool = False,
    enforce_max_gpu_count: bool = True,
    time_limit_s: float | None = 600.0,
    mip_gap: float | None = 0.0,
    threads: int | None = 8,
    seed: int | None = 1,
    objective_order: tuple[str, ...] | list[str] | None = None,
    optimization_mode: str = "gpu_first",
    structural_weight: float | None = None,
    gpu_normalizer: float | None = None,
    structural_normalizer: float | None = None,
    conservative_3g_mu: bool = False,
    verbose: bool = False,
) -> ClusterState:
    """Jointly choose target GPU layouts and workload placements.

    The model enumerates full, hardware-supported physical A100 MIG layouts
    with explicit slice positions. Selected layout slots may remain unused, but
    no arbitrary or unusable slice placement is created.
    """

    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError as exc:
        raise RuntimeError("joint Stage 1+2 MILP requires gurobipy") from exc

    start_time = time.perf_counter()
    max_gpu_count = int(max_gpu_count)
    if max_gpu_count < 0:
        raise ValueError(f"max_gpu_count must be non-negative, got {max_gpu_count}")

    layouts = fragment_free_physical_layouts()
    if any(any(profile == "unusable" for _, _, profile in layout.intervals) for layout in layouts):
        raise RuntimeError("joint MILP received a layout with unusable slices")
    options = _options_from_feasible_df(feasible_option_df)
    options_by_id = {option.option_id: option for option in options}
    options_by_profile: dict[str, list[JointServingOption]] = {}
    for option in options:
        options_by_profile.setdefault(option.profile, []).append(option)

    active_demands = {
        str(workload): float(rate)
        for workload, rate in demand.items()
        if float(rate) > 1e-12
    }
    if not active_demands:
        state = ClusterState(gpus=[], metadata={"build_method": "joint_stage1_stage2_milp"})
        ensure_state_metadata(state)
        return state

    candidate_gpu_ids = _candidate_gpu_ids(prev_state, max_gpu_count)
    if not candidate_gpu_ids:
        raise ValueError("No candidate GPU IDs available for non-empty demand")
    old_slot_map = _old_slots(prev_state)

    model = gp.Model(f"joint_stage1_stage2_{scenario_id}")
    if not verbose:
        model.Params.OutputFlag = 0
    if seed is not None:
        model.Params.Seed = int(seed)
    if time_limit_s is not None:
        model.Params.TimeLimit = float(time_limit_s)
    if mip_gap is not None:
        model.Params.MIPGap = float(mip_gap)
    if threads is not None:
        model.Params.Threads = int(threads)

    y = {
        (gpu_id, layout.layout_id): model.addVar(vtype=GRB.BINARY, name=f"y_{gpu_id}_{layout.layout_id}")
        for gpu_id in candidate_gpu_ids
        for layout in layouts
    }

    x: dict[tuple[int, int, int, int], Any] = {}
    for gpu_id in candidate_gpu_ids:
        for layout in layouts:
            for slot_idx, (_, _, profile) in enumerate(layout.slots):
                for option in options:
                    if not profile_compatible(str(option.profile), str(profile)):
                        continue
                    if option.workload not in active_demands:
                        continue
                    x[(gpu_id, layout.layout_id, slot_idx, option.option_id)] = model.addVar(
                        vtype=GRB.BINARY,
                        name=f"x_{gpu_id}_{layout.layout_id}_{slot_idx}_{option.option_id}",
                    )

    for gpu_id in candidate_gpu_ids:
        model.addConstr(
            gp.quicksum(y[(gpu_id, layout.layout_id)] for layout in layouts) <= 1,
            name=f"one_layout_{gpu_id}",
        )

    for gpu_id in candidate_gpu_ids:
        for layout in layouts:
            for slot_idx, _slot in enumerate(layout.slots):
                terms = [
                    var
                    for (gid, lid, sid, _), var in x.items()
                    if gid == gpu_id and lid == layout.layout_id and sid == slot_idx
                ]
                if terms:
                    model.addConstr(
                        gp.quicksum(terms) <= y[(gpu_id, layout.layout_id)],
                        name=f"slot_capacity_{gpu_id}_{layout.layout_id}_{slot_idx}",
                    )

    if fix_gpu_count:
        model.addConstr(
            gp.quicksum(y.values()) == max_gpu_count,
            name="fixed_target_gpu_count",
        )
    elif enforce_max_gpu_count:
        model.addConstr(
            gp.quicksum(y.values()) <= max_gpu_count,
            name="max_target_gpu_count",
        )

    for gpu_id in candidate_gpu_ids:
        assigned_terms = [
            var
            for (gid, _, _, _), var in x.items()
            if gid == gpu_id
        ]
        if assigned_terms:
            model.addConstr(
                gp.quicksum(assigned_terms)
                >= gp.quicksum(y[(gpu_id, layout.layout_id)] for layout in layouts),
                name=f"no_empty_selected_gpu_{gpu_id}",
            )

    physical_mu = {(str(row["workload"]), str(row["profile"]), int(row["batch"])): float(row["mu"])
                   for row in feasible_option_df.to_dict("records")}

    def credited_mu(option, slot_profile):
        # conservative_3g_mu: a 3g option is credited min(mu_3g, mu_4g) wherever it
        # is placed, the same rule SliceWise's Stage 1 plans with.
        if conservative_3g_mu and str(option.profile) == "3g":
            key3 = (option.workload, "3g", option.batch)
            return min(physical_mu[key3], physical_mu.get((option.workload, "4g", option.batch), physical_mu[key3]))
        return physical_mu[(option.workload, slot_profile, option.batch)]

    for workload, required in active_demands.items():
        terms = [
            credited_mu(options_by_id[option_id], layouts[layout_id].slots[slot_idx][2]) * var
            for (_, layout_id, slot_idx, option_id), var in x.items()
            if options_by_id[option_id].workload == workload
        ]
        model.addConstr(
            gp.quicksum(terms) >= float(required),
            name=f"demand_{workload}",
        )

    gpu_count_expr = gp.quicksum(y.values())
    exact_expr = gp.quicksum(
        var
        for (gpu_id, layout_id, slot_idx, option_id), var in x.items()
        for start, end, profile in [layouts[layout_id].slots[slot_idx]]
        for old in [old_slot_map.get((int(gpu_id), int(start), int(end), str(profile)))]
        if old is not None
        and old.workload == options_by_id[option_id].workload
        and old.profile == profile
        and options_by_id[option_id].profile == profile
    )
    mig_expr = gp.quicksum(
        var
        for (gpu_id, layout_id, slot_idx, _), var in x.items()
        for start, end, profile in [layouts[layout_id].slots[slot_idx]]
        if (int(gpu_id), int(start), int(end), str(profile)) in old_slot_map
    )
    instance_count_expr = gp.quicksum(x.values())
    source_workload_count = sum(1 for old in old_slot_map.values() if old.workload is not None)
    source_mig_count = len(old_slot_map)
    target_mig_count_expr = gp.quicksum(
        len(layout.slots) * y[(gpu_id, layout.layout_id)]
        for gpu_id in candidate_gpu_ids
        for layout in layouts
    )
    preserved_mig_layout_expr = gp.quicksum(
        sum(
            1
            for start, end, profile in layout.slots
            if (int(gpu_id), int(start), int(end), str(profile)) in old_slot_map
        )
        * y[(gpu_id, layout.layout_id)]
        for gpu_id in candidate_gpu_ids
        for layout in layouts
    )
    pod_edit_expr = source_workload_count + instance_count_expr - 2 * exact_expr
    mig_edit_expr = source_mig_count + target_mig_count_expr - 2 * preserved_mig_layout_expr
    structural_edit_expr = pod_edit_expr + mig_edit_expr

    objective_order = tuple(objective_order or ("exact_workload",))
    valid_objectives = {"exact_workload", "mig_placement"}
    unknown_objectives = [name for name in objective_order if name not in valid_objectives]
    if unknown_objectives:
        raise ValueError(
            f"Unknown joint MILP objectives: {unknown_objectives}; "
            f"valid={sorted(valid_objectives)}"
        )
    if len(set(objective_order)) != len(objective_order):
        raise ValueError(f"Duplicate joint MILP objectives are not allowed: {objective_order}")

    model.ModelSense = GRB.MINIMIZE
    objective_exprs = {
        "exact_workload": -exact_expr,
        "mig_placement": -mig_expr,
    }
    valid_modes = {"gpu_first", "structural_first", "weighted"}
    if optimization_mode not in valid_modes:
        raise ValueError(f"Unknown optimization_mode={optimization_mode!r}; valid={sorted(valid_modes)}")

    if fix_gpu_count:
        priority = len(objective_order)
        for index, objective_name in enumerate(objective_order):
            model.setObjectiveN(
                objective_exprs[objective_name],
                index=index,
                priority=priority - index,
                weight=1.0,
                name=objective_name,
            )
    elif optimization_mode == "gpu_first":
        model.setObjectiveN(gpu_count_expr, index=0, priority=5, weight=1.0, name="gpu_count")
        priority = len(objective_order)
        for offset, objective_name in enumerate(objective_order, start=1):
            model.setObjectiveN(
                objective_exprs[objective_name],
                index=offset,
                priority=priority - offset + 1,
                weight=1.0,
                name=objective_name,
            )
    elif optimization_mode == "structural_first":
        model.setObjectiveN(
            structural_edit_expr,
            index=0,
            priority=3,
            weight=1.0,
            name="structural_changes",
        )
        model.setObjectiveN(
            gpu_count_expr,
            index=1,
            priority=2,
            weight=1.0,
            name="gpu_count",
        )
        model.setObjectiveN(
            instance_count_expr,
            index=2,
            priority=1,
            weight=1.0,
            name="instance_count",
        )
    else:
        if structural_weight is None or float(structural_weight) < 0:
            raise ValueError("weighted optimization requires structural_weight >= 0")
        gpu_scale = max(float(gpu_normalizer or 1.0), 1.0)
        structural_scale = max(float(structural_normalizer or 1.0), 1.0)
        weighted_expr = (
            gpu_count_expr / gpu_scale
            + float(structural_weight) * structural_edit_expr / structural_scale
        )
        model.setObjectiveN(
            weighted_expr,
            index=0,
            priority=3,
            weight=1.0,
            name="normalized_weighted_tradeoff",
        )
        model.setObjectiveN(
            gpu_count_expr,
            index=1,
            priority=2,
            weight=1.0,
            name="gpu_count_tiebreak",
        )
        model.setObjectiveN(
            structural_edit_expr,
            index=2,
            priority=1,
            weight=1.0,
            name="structural_change_tiebreak",
        )

    objective_passes = []
    def record_pass(m, where):
        if where == GRB.Callback.MULTIOBJ:
            value = float(m.cbGet(GRB.Callback.MULTIOBJ_OBJBST))
            bound = float(m.cbGet(GRB.Callback.MULTIOBJ_OBJBND))
            objective_passes.append({
                "objective_count": int(m.cbGet(GRB.Callback.MULTIOBJ_OBJCNT)),
                "status": _status_name(int(m.cbGet(GRB.Callback.MULTIOBJ_STATUS)), GRB),
                "objective_value": value, "objective_bound": bound,
                "mip_gap": abs(value-bound)/max(abs(value), 1e-10),
            })
    model.optimize(record_pass)
    status = _status_name(model.Status, GRB)
    if model.SolCount <= 0:
        exc = RuntimeError(f"joint Stage 1+2 MILP produced no solution; status={status}")
        exc.solver_metrics = {"solver_status": status, "mip_gap": _safe_mip_gap(model),
                              "node_count": float(model.NodeCount), "objective_passes": objective_passes,
                              "candidate_gpu_count": len(candidate_gpu_ids)}
        raise exc

    gpus: list[GPUState] = []
    selected_layouts: dict[int, str] = {}
    for gpu_id in sorted(candidate_gpu_ids):
        selected = [layout for layout in layouts if y[(gpu_id, layout.layout_id)].X > 0.5]
        if not selected:
            continue
        if len(selected) != 1:
            raise RuntimeError(f"GPU {gpu_id} selected {len(selected)} layouts")
        layout = selected[0]
        selected_layouts[int(gpu_id)] = layout.name
        instances: list[MigInstance] = []
        for slot_idx, (start, end, profile) in enumerate(layout.intervals):
            if profile in EMPTY_PROFILES:
                instances.append(MigInstance(start=int(start), end=int(end), profile=str(profile)))
                continue
            option = _selected_slot_option(
                x=x,
                options_by_id=options_by_id,
                gpu_id=int(gpu_id),
                layout_id=int(layout.layout_id),
                slot_idx=int(slot_idx),
            )
            if option is None:
                instances.append(MigInstance(start=int(start), end=int(end), profile=str(profile)))
            else:
                old = old_slot_map.get((int(gpu_id), int(start), int(end), str(profile)))
                exact_preserved = bool(
                    old is not None
                    and old.workload == option.workload
                    and old.profile == str(profile)
                    and option.profile == str(profile)
                )
                instances.append(
                    MigInstance(
                        start=int(start),
                        end=int(end),
                        profile=str(profile),
                        workload=option.workload,
                        batch=option.batch,
                        mu=float(option.mu),
                        preserved=exact_preserved,
                    )
                )
        gpu = GPUState(gpu_id=int(gpu_id), source="real", instances=instances)
        gpu.sort_instances()
        gpus.append(gpu)

    state = ClusterState(gpus=sorted(gpus, key=lambda item: int(item.gpu_id)), metadata={})
    state.metadata["build_method"] = "joint_stage1_stage2_milp"
    state.metadata["build_metrics"] = {
        "solver_status": status,
        "objective_passes": objective_passes,
        "serving_option_count": len(options),
        "optimality_proven": bool(model.Status == GRB.OPTIMAL),
        "mip_gap": _safe_mip_gap(model),
        "gurobi_threads": int(threads) if threads is not None else 0,
        "gurobi_seed": int(seed) if seed is not None else None,
        "configured_mip_gap": float(mip_gap) if mip_gap is not None else None,
        "elapsed_time_sec": float(time.perf_counter() - start_time),
        "num_vars": int(model.NumVars),
        "num_constraints": int(model.NumConstrs),
        "node_count": float(model.NodeCount),
        "max_gpu_count": int(max_gpu_count),
        "fix_gpu_count": bool(fix_gpu_count),
        "enforce_max_gpu_count": bool(enforce_max_gpu_count),
        "objective_order": objective_order,
        "optimization_mode": optimization_mode,
        "structural_weight": structural_weight,
        "gpu_normalizer": gpu_normalizer,
        "structural_normalizer": structural_normalizer,
        "gpu_count": int(round(gpu_count_expr.getValue())),
        "exact_preserve": int(round(exact_expr.getValue())),
        "mig_preserve": int(round(mig_expr.getValue())),
        "mig_layout_preserve": int(round(preserved_mig_layout_expr.getValue())),
        "source_workload_placements": int(source_workload_count),
        "source_mig_placements": int(source_mig_count),
        "target_mig_placements": int(round(target_mig_count_expr.getValue())),
        "pod_placement_edits": int(round(pod_edit_expr.getValue())),
        "mig_placement_edits": int(round(mig_edit_expr.getValue())),
        "structural_edits": int(round(structural_edit_expr.getValue())),
        "instance_count": int(round(instance_count_expr.getValue())),
        "layout_count": int(len(layouts)),
        "candidate_gpu_count": int(len(candidate_gpu_ids)),
        "selected_layouts": selected_layouts,
    }
    from ..target_materializer.physical_capacity import assign_physical_capacity
    assign_physical_capacity(state, feasible_option_df)
    assert_valid_cluster_state(state)
    ensure_state_metadata(state)
    return state


__all__ = ["solve_joint_stage1_stage2_milp"]

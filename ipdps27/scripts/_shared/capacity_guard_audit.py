"""Audit all topological prefixes using minimum-weight closed sets (LP)."""
from collections import defaultdict


def audit_capacity_guards(plan):
    import gurobipy as gp
    from gurobipy import GRB
    from migrant_core.transition_planner.internal.state_diff import provided_by_workload

    nodes = list(plan.get("phased_action_plan", {}).get("nodes", []))
    by_id = {str(n["id"]): n for n in nodes}
    required = plan.get("final_plan", {}).get("required", {})
    initial = provided_by_workload(plan["initial_runtime_state"])
    deps = {key: set(map(str, node.get("dependsOn", []))) for key, node in by_id.items()}
    if any(not parents <= by_id.keys() for parents in deps.values()):
        raise ValueError("DAG contains unresolved dependencies")
    ancestors = {}
    def visit(key, pending):
        if key in pending:
            raise ValueError("Cyclic DAG")
        if key not in ancestors:
            ancestors[key] = set(deps[key])
            for parent in deps[key]:
                ancestors[key].update(visit(parent, pending | {key}))
        return ancestors[key]
    for key in by_id:
        visit(key, set())
    deltas = {key: defaultdict(float) for key in by_id}
    consumers = defaultdict(set)
    for key, node in by_id.items():
        action = node.get("action", {})
        for rec in action.get("producesCapacity", []):
            deltas[key][str(rec["workload"])] += float(rec["mu"])
        for rec in action.get("consumesCapacity", []):
            workload = str(rec["workload"])
            deltas[key][workload] -= float(rec["mu"])
            if float(rec["mu"]) > 0 and float(required.get(workload, 0)) > 1e-12:
                consumers[key].add(workload)
    # Closed-set polytope is integral: x_child <= x_parent, 0 <= x <= 1.
    # Force a and its ancestors completed, descendants not completed. This
    # minimizes capacity over every legal prefix ending with consumer a.
    bad, details = set(), []
    with gp.Model("capacity_prefix_audit") as model:
        model.Params.OutputFlag = 0
        model.Params.Threads = 1
        x = {key: model.addVar(lb=0, ub=1) for key in by_id}
        for key, parents in deps.items():
            for parent in parents:
                model.addConstr(x[key] <= x[parent])
        for consumer, workloads in consumers.items():
            mandatory = ancestors[consumer] | {consumer}
            forbidden = {key for key in by_id if consumer in ancestors[key]}
            for key in by_id:
                x[key].LB = 1 if key in mandatory else 0
                x[key].UB = 0 if key in forbidden else 1
            for workload in workloads:
                model.setObjective(gp.quicksum(deltas[key][workload] * x[key] for key in by_id), GRB.MINIMIZE)
                model.optimize()
                if model.Status != GRB.OPTIMAL:
                    raise RuntimeError("Capacity-prefix audit LP failed")
                capacity = float(initial.get(workload, 0)) + model.ObjVal
                floor = float(required[workload])
                if capacity < floor - 1e-7 * max(1, floor):
                    bad.add(consumer)
                    details.append({"action": consumer, "workload": workload,
                                    "minimum_prefix_capacity": capacity, "required": floor,
                                    "witness_prefix": [key for key in by_id if x[key].X > 0.5]})
    return {"unguarded_action_count": len(bad), "consuming_action_count": len(consumers),
            "unguarded_witnesses": details}

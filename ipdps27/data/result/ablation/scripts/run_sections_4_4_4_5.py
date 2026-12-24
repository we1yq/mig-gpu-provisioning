"""Checkpointed offline evaluation, with frozen sources and explicit statuses."""
import argparse
import copy
import json
import pickle
import time
from collections import Counter
from pathlib import Path

import joint_vs_staged_final as joint
import stage_contract_ablation as abl
import plan_quality_controlled as pq
from capacity_guard_audit import audit_capacity_guards
from eval_run_metadata import base_run_config, solve_record, write_run_config
from gpu_budget_frontier_joint import point_metrics, run_stage3, write_csv
from industrial_transition_probe import industrial_scenarios, allocation_to_state
from progressive_churn_simulation import generate_churn_sequence, DEFAULT_SEEDS, empty_allocation, zero_demand
from stage2_exact_milp_scalability import extend_mock_physical_id_pool, selected_scales, scaled_demand
from stage2_weighted_dag_makespan_legacy_t import empirical_action_weights
from stage1_inputs import conservative_3g_option_dataframe

ROOT = Path(__file__).resolve().parent
# Joint-vs-staged scaling points: name -> target minimum GPU count.  The demand
# scale of each point is calibrated with the Stage-1 MILP (the same conservative
# 3g view SliceWise plans with), so the sizes stay 7*2^k for any catalog.
STAGE3_PLANNING_FAILURES = (
    "stage3 produced non-executable blocked actions",
    "cannot bind physical lifetimes of a cyclic DAG",
    "stage3 produced a cyclic dependency graph",
    "stage3 simulated execution did not reach target",
)
JOINT_SCALE_TARGETS = {"S8": 8, "S16": 16, "S32": 32, "S64": 64, "S128": 128, "S256": 256}


def calibrate_scale(demand, df, nominal):
    """Smallest bisection scale whose Stage-1 minimum GPU count is `nominal`."""
    stage1_df = conservative_3g_option_dataframe(df)
    history = []

    def count(scale):
        milp = pq.solve_milp_gurobi_batch_unified(stage1_df, [scale * demand[w] for w in pq.WORKLOADS],
            n_workloads=len(pq.WORKLOADS), threads=8, seed=1, mip_gap=0, apply_option_pruning=False)
        assert milp["optimality_proven"]
        history.append({"scale": scale, "gpu": milp["gpu_count"]})
        return milp["gpu_count"]

    lo, hi = 0.0, 1.0
    while count(hi) < nominal:
        hi *= 2
    for _ in range(30):
        mid = (lo + hi) / 2
        gpu = count(mid)
        if gpu == nominal:
            return mid, history
        if gpu < nominal:
            lo = mid
        else:
            hi = mid
    raise RuntimeError(f"no scale reaches exactly {nominal} GPUs: {history[-5:]}")


class Run:
    def __init__(self, path):
        self.path = path
        if (path / "run_config.json").exists():
            previous = json.loads((path / "run_config.json").read_text())
            if previous.get("implementation_revision") != "physical-mu-cleanup-v1":
                raise ValueError("Use a new result directory: cached results predate capacity fixes")
        path.mkdir(parents=True, exist_ok=True)
        self.cfg = base_run_config(root=ROOT.parent, experiment="sections_4_4_4_5")
        self.cfg.update(trace_seeds=list(DEFAULT_SEEDS), random_materialization_seeds=[17, 29, 43],
                        implementation_revision="physical-mu-cleanup-v1", round_numbering="R1-R15",
                        joint_time_limit_s=600, guard_audit="all topological prefixes, closed-set LP",
                        sw_w="random linear objective, not uniform feasible sampling")
        self.df = pq.build_feasible_option_df()
        self.weights, self.routes, wr = empirical_action_weights()
        write_csv(path / "weights.csv", wr)
        self.rows = []
        if (path / "run_config.json").exists():
            self.cfg = json.loads((path / "run_config.json").read_text())
            if self.cfg.get("implementation_revision") != "physical-mu-cleanup-v1":
                raise ValueError("Use a new result directory: cached results predate capacity fixes")
        if (path / "rows.pkl").exists():
            self.rows = pickle.loads((path / "rows.pkl").read_bytes())
        self.flush()

    def flush(self):
        write_run_config(self.path / "run_config.json", self.cfg)
        if self.rows:
            write_csv(self.path / "results.csv", self.rows)
            (self.path / "rows.pkl").write_bytes(pickle.dumps(self.rows))

    def target(self, name, demand, prev=None, delta=True, random_seed=None, logical=None, continuity=None):
        (self.path / "targets").mkdir(exist_ok=True)
        cache = self.path / "targets" / (name+".pkl")
        if cache.exists():
            return pickle.loads(cache.read_bytes())
        if logical is None:
            r = pq.run_ours_target(scenario_id=name, demand=demand, feasible_df=self.df,
                                  prev_state=prev, use_stage1_logical_delta=delta,
                                  stage2_kwargs={"random_objective_seed": random_seed} if random_seed is not None else {},
                                  **({"stage1_continuity_objective": continuity} if continuity else {}))
        else:
            started = time.perf_counter()
            state = pq.build_target_state_from_milp(logical.milp, prev_state=prev,
                feasible_option_df=self.df, workload_names=pq.WORKLOADS,
                arrival_rate=[demand[w] for w in pq.WORKLOADS], random_objective_seed=random_seed)
            elapsed = time.perf_counter() - started
            metrics = state.metadata["build_metrics"]
            assert metrics["optimality_proven"]
            result = pq.cluster_state_to_allocation_result(method="SW-W", scenario_id=name, state=state,
                runtime_sec=logical.stage1_sec+elapsed, stage_runtime_sec={}, metadata=metrics)
            r = pq.OursRound(result=result, state=state, milp=logical.milp,
                            stage1_sec=logical.stage1_sec, stage2_sec=elapsed)
        record = solve_record(scenario_id=name, role="target_or_source", ours_round=r)
        record.update(stage1_mip_gap=r.milp.get("mip_gap"), stage2_mip_gap=r.state.metadata.get("build_metrics", {}).get("mip_gap"))
        self.cfg["solves"].append(record)
        with open(self.path / "targets" / (name+".pkl"), "wb") as f:
            pickle.dump(r, f)
        self.flush()
        return r

    def evaluate(self, name, group, variant, source, target, sd, td, **extra):
        for existing in self.rows:
            if existing.get("transition") == name and existing.get("method") == variant:
                return existing
        started = time.perf_counter()
        try:
            full = run_stage3(transition_id=name, method=variant, source_state=source.state,
                             target_state=target.state, source_demand=sd, target_demand=td)
        except RuntimeError as exc:
            # Stage 3 failing to construct a plan is a recorded outcome, not a crash.
            if not any(marker in str(exc) for marker in STAGE3_PLANNING_FAILURES):
                raise
            sim = pq.allocation_similarity(source.result, target.result)
            ns, nt = len(pq.instance_records(source.result)), len(pq.instance_records(target.result))
            preserved = sim["preserved_placements"]
            row = dict(transition=name,group=group,method=variant,**extra,
                       dag_valid=False,reached_target=False,stage3_valid=False,stage3_error=str(exc),
                       target_gpu_count=target.result.gpu_count,source_instances=ns,target_instances=nt,
                       preserved_placements=preserved,preservation_rate=preserved/max(ns,1),
                       placement_edits=ns+nt-2*preserved,
                       logical_l1=abl.posthoc_logical_l1(source.state,target.milp,self.df) if target.milp else None)
            (self.path / "plans").mkdir(exist_ok=True)
            (self.path / "plans" / f"{name}_{variant}.pkl").write_bytes(pickle.dumps(
                dict(source=source,target=target,source_demand=sd,target_demand=td,error=str(exc))))
            self.rows.append(row)
            self.flush()
            print(name,variant,"BLOCKED",flush=True)
            return row
        stage3_sec = time.perf_counter()-started
        plan, removed = abl.without_capacity_edges(full) if variant == "SW-C" else (full, 0)
        (self.path / "plans").mkdir(exist_ok=True)
        with open(self.path / "plans" / f"{name}_{variant}.pkl", "wb") as f:
            pickle.dump({"plan":plan,"source":source,"target":target,"source_demand":sd,"target_demand":td},f)
        try:
            audit = audit_capacity_guards(plan)
        except ValueError as exc:
            sim = pq.allocation_similarity(source.result, target.result)
            ns, nt = len(pq.instance_records(source.result)), len(pq.instance_records(target.result))
            preserved_count = sim["preserved_placements"]
            preserved = preserved_count / max(ns, 1)
            row = dict(transition=name, group=group, method=variant, **extra,
                       dag_valid=False, dag_error=str(exc), target_gpu_count=target.result.gpu_count,
                       source_instances=ns, target_instances=nt,
                       preservation_rate=preserved, preserved_placements=preserved_count,
                       placement_edits=ns+nt-2*preserved_count, capacity_edges_removed=removed,
                       logical_l1=abl.posthoc_logical_l1(source.state,target.milp,self.df) if target.milp else None)
            self.rows.append(row)
            self.flush()
            print(name, variant, "INVALID DAG", str(exc), flush=True)
            return row
        row = point_metrics(transition_id=name, change=group, method=variant,
            gpu_min=int(target.result.gpu_count), budget=int(target.result.gpu_count),
            source=source.result, target=target.result, source_state=source.state, target_state=target.state,
            plan=plan, solve_sec=target.stage1_sec+target.stage2_sec, solver_metrics={},
            weights=self.weights, model_route_weights=self.routes)
        witness = audit.pop("unguarded_witnesses")
        logical = abl.logical_counts_from_milp(target.milp, self.df) if target.milp else Counter()
        source_pairs = Counter(pq.current_workload_profile_counts(source.state))
        physical = Counter(pq.current_workload_profile_counts(target.state))
        pairs = logical or physical
        overlap = sum(min(source_pairs[k], pairs[k]) for k in source_pairs | pairs)
        l1 = sum(abs(source_pairs[k]-pairs[k]) for k in source_pairs | pairs)
        assert l1 == sum(source_pairs.values())+sum(pairs.values())-2*overlap
        row.update(group=group, dag_valid=True, **extra, **audit,
            **abl.modeled_capacity_deficit(plan, self.weights, self.routes),
            logical_l1=l1, pair_overlap=overlap,
            pair_overlap_basis="logical" if logical else "physical",
            physical_pair_overlap=sum(min(source_pairs[k], physical[k]) for k in source_pairs | physical),
            pair_to_exact=float(row["preserved_placements"])/overlap if overlap else None,
            preservation_rate=float(row["preserved_placements"])/max(1, row["source_instances"]),
            placement_edits=row["source_instances"]+row["target_instances"]-2*row["preserved_placements"],
            capacity_edges_removed=removed, stage3_planning_sec=stage3_sec,
            total_planning_sec=target.stage1_sec+target.stage2_sec+stage3_sec,
            temporary_gpu=max(0, int(full.get("peak_active_gpu", 0))-max(source.result.gpu_count,target.result.gpu_count)),
            service_min_ratio=pq.service_rate_coverage(target.result, td)[0],
            unusable_fragment_slices=abl.unusable_fragment_slices(target.state))
        row["reached_target"] = bool(full.get("reached_target", True))
        row["stage3_valid"] = row["reached_target"] and row["dag_valid"]
        if not row["reached_target"]:
            row["stage3_error"] = "Planner did not reach target; timing/safety diagnostics are not valid for a complete transition"
        (self.path / "plans").mkdir(exist_ok=True)
        with open(self.path / "plans" / f"{name}_{variant}.pkl", "wb") as f:
            pickle.dump({"plan":plan,"source":source,"target":target,"source_demand":sd,"target_demand":td},f)
        if witness:
            (self.path / "plans" / f"{name}_{variant}_witness.json").write_text(json.dumps(witness, indent=2))
        self.rows.append(row)
        self.flush()
        print(name, variant, "GPU",target.result.gpu_count,"W",row["preserved_placements"],
              "unguarded",row["unguarded_action_count"],"CP",round(row["weighted_critical_path_sec"],3),flush=True)
        return row

    def joint_case(self, name, group, source, sd, td, repeat):
        completed = {row.get("method") for row in self.rows
                     if row.get("transition") == f"{name}_r{repeat}"}
        if {"SW", "Joint"} <= completed:
            return
        staged = self.target(f"{name}_r{repeat}_SW", td, source.state)
        row = self.evaluate(f"{name}_r{repeat}",group,"SW",source,staged,sd,td,repeat=repeat,case=name)
        row.update(joint.model_metrics_staged(staged))
        self.flush()
        started=time.perf_counter()
        try:
            state=joint.solve_joint_stage1_stage2_milp(scenario_id=f"{name}_r{repeat}",demand=td,
                feasible_option_df=self.df,prev_state=source.state,max_gpu_count=staged.result.gpu_count+3,
                fix_gpu_count=False,enforce_max_gpu_count=False,time_limit_s=600,
                objective_order=("exact_workload",), optimization_mode="gpu_first",
                conservative_3g_mu=True)
            elapsed=time.perf_counter()-started
            metrics=state.metadata["build_metrics"]
        except RuntimeError as exc:
            if not hasattr(exc,"solver_metrics"):
                raise
            metrics=exc.solver_metrics
            self.rows.append(dict(case=name,transition=f"{name}_r{repeat}",group=group,method="Joint",repeat=repeat,
                                  target_solve_sec=time.perf_counter()-started,**metrics))
            self.cfg["solves"].append(dict(scenario_id=name,role="joint",**metrics))
            self.flush()
            return
        assert metrics["candidate_gpu_count"] >= staged.result.gpu_count+3
        self.cfg["solves"].append(dict(scenario_id=name,role="joint",**metrics))
        result=pq.cluster_state_to_allocation_result(method="Joint",scenario_id=name,state=state,
            runtime_sec=elapsed,stage_runtime_sec={},metadata=metrics)
        target=pq.OursRound(result=result,state=state,milp={},stage1_sec=elapsed,stage2_sec=0)
        row=self.evaluate(f"{name}_r{repeat}",group,"Joint",source,target,sd,td,repeat=repeat,case=name)
        row.update(metrics)
        row["objective_passes"]=json.dumps(metrics["objective_passes"])
        row["quality_comparison_eligible"]=metrics["optimality_proven"]
        self.flush()

    def run_joint(self):
        scenarios, transitions=industrial_scenarios()
        for name,_,sk,tk in transitions:
            sd,td=scenarios[sk],scenarios[tk]
            source=self.target(name+"_source",sd)
            for repeat in range(3):
                self.joint_case(name,"controlled",source,sd,td,repeat)
        calibration=self.cfg.setdefault("scale_calibration",{})
        for name,nominal in JOINT_SCALE_TARGETS.items():
            if name not in calibration:
                scale,history=calibrate_scale(pq.demand_for("scaled_mix"),self.df,nominal)
                calibration[name]=dict(target_gpu=nominal,scale=scale,history=history)
                self.flush()
            scale=calibration[name]["scale"]
            sd,td=scaled_demand(pq,"base_mix",scale),scaled_demand(pq,"scaled_mix",scale)
            source=self.target(name+"_source",sd)
            self.joint_case(name,"scaling",source,sd,td,0)

    def ablation_step(self,name,group,current,sd,td,trace_seed):
        sw=self.target(name+"_SW",td,current["SW"].state)
        targets={"SW":sw,"SW-delta":self.target(name+"_delta",td,current["SW-delta"].state,delta=False),
                 # SW-O: Stage 1 maximizes the (workload, size) count overlap instead of the L1 distance.
                 "SW-O":self.target(name+"_overlap",td,current["SW-O"].state,continuity="exact_pair_carryover")}
        for seed in [17,29,43]:
            key=f"SW-W-{seed}"
            logical=sw if group=="controlled" else self.target(name+f"_W{seed}_logical",td,current[key].state)
            targets[key]=self.target(name+f"_W{seed}",td,current[key].state,random_seed=seed,logical=logical)
            if group=="controlled":
                assert abl.logical_counts_from_milp(targets[key].milp,self.df) == abl.logical_counts_from_milp(sw.milp,self.df)
        for key,target in targets.items():
            variant="SW-W" if key.startswith("SW-W-") else key
            self.evaluate(name+"_"+key,group,variant,current[key],target,sd,td,
                          trace_seed=trace_seed,random_seed=int(key.split("-")[-1]) if variant=="SW-W" else "")
        self.evaluate(name+"_SW-C",group,"SW-C",current["SW"],sw,sd,td,trace_seed=trace_seed,random_seed="")
        return targets

    def run_ablation(self):
        scenarios,transitions=industrial_scenarios()
        variants=["SW","SW-delta","SW-O","SW-W-17","SW-W-29","SW-W-43"]
        for name,_,sk,tk in transitions:
            source=self.target(name+"_source",scenarios[sk])
            self.ablation_step(name,"controlled",dict.fromkeys(variants,source),scenarios[sk],scenarios[tk],"")
        for seed in DEFAULT_SEEDS:
            trace=generate_churn_sequence(seed)
            empty=empty_allocation()
            initial=pq.OursRound(result=empty,state=allocation_to_state(empty),milp={},stage1_sec=0,stage2_sec=0)
            current=dict.fromkeys(variants,initial)
            for idx,event in enumerate(trace):
                current=self.ablation_step(f"s{seed}_R{idx+1}","chained",current,
                    trace[idx-1]["demand"] if idx else zero_demand(),event["demand"],seed)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("kind",choices=["joint","ablation"])
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    extend_mock_physical_id_pool()
    r=Run(args.output)
    if args.kind=="joint": r.run_joint()
    else: r.run_ablation()
    r.cfg["complete"]=True
    r.flush()


if __name__=="__main__": main()

"""Stage-contract ablation on the frozen 30-minute trace, R1 initialization included."""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT.parents[1] / "algorithms"), str(ROOT.parents[1] / "algorithms/slicewise")]

import plan_quality_controlled as pq
import run_sections_4_4_4_5 as base
import stage_contract_ablation as abl
from capacity_guard_audit import audit_capacity_guards
from trace_refresh_common import TRACE, OUT, solver_lock
from industrial_transition_probe import allocation_to_state
from progressive_churn_simulation import empty_allocation

INPUT = TRACE / "30min"
OUTDIR = OUT / "ablation"
SW_DIR = OUT / "audit/30min/plans"


def write_rows(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


class Study(base.Run):
    def __init__(self):
        super().__init__(OUTDIR)
        self.cfg.update(experiment="trace_refresh_20260925_30min_stage_contract_ablation",
                        input=str(INPUT), rounds=48, initialization_round="R1",
                        variants=["SW", "SW-delta", "SW-O", "SW-W-17", "SW-W-29", "SW-W-43", "SW-C"],
                        solver={"gurobi": "13.0.1", "Threads": 8, "Seed": 1,
                                "MIPGap": 0, "time_limit": None, "accepted_status": "OPTIMAL"},
                        chain_policy="Each non-SW variant feeds its own previous target; SW reuses frozen §4.3 targets.",
                        controlled_cases="Existing §4.5 controlled T0-T5 are not rerun.")

    def sw_round(self, round_no):
        # Targets and source states are the frozen §4.3 SW allocations.
        candidates = [INPUT / "run/targets" / f"R{round_no}.pkl"]
        for p in candidates:
            if p.exists():
                value = pickle.loads(p.read_bytes())
                if isinstance(value, dict):
                    value = value.get("ours", value.get("target", value))
                if not hasattr(value, "state") or not hasattr(value, "result"):
                    raise TypeError(f"Unexpected frozen SW cache format: {p}")
                return value, str(p)
            raise FileNotFoundError(f"waiting for frozen SW round R{round_no}: {candidates[0]}")

    def evaluate_sw_c(self, transition, source, target, source_demand, target_demand, round_no):
        cache = SW_DIR / f"R{round_no}_ours.pkl"
        if not cache.exists():
            return self.evaluate(transition, "trace_refresh", "SW-C", source, target,
                                 source_demand, target_demand, round_no=round_no)
        plan = pickle.loads(cache.read_bytes())
        source_counts = pq.current_workload_profile_counts(source.state)
        target_counts = pq.current_workload_profile_counts(target.state)
        if (pq.current_workload_profile_counts(plan.get("initial_runtime_state")) != source_counts or
                pq.current_workload_profile_counts(plan.get("target_state")) != target_counts):
            raise ValueError(f"Agent A SW plan state mismatch for R{round_no}: {cache}")
        original = base.run_stage3
        try:
            base.run_stage3 = lambda **kwargs: plan
            return self.evaluate(transition, "trace_refresh", "SW-C", source, target,
                                 source_demand, target_demand, round_no=round_no)
        finally:
            base.run_stage3 = original

    def make_target(self, name, demand, previous, variant):
        cache = OUTDIR / "targets" / f"{name}.pkl"
        if cache.exists():
            target = pickle.loads(cache.read_bytes())
        else:
            kwargs = {}
            if variant == "SW-delta":
                kwargs["use_stage1_logical_delta"] = False
            elif variant == "SW-O":
                kwargs["stage1_continuity_objective"] = "exact_pair_carryover"
            elif variant.startswith("SW-W-"):
                kwargs["stage2_kwargs"] = {"random_objective_seed": int(variant.rsplit("-", 1)[1])}
            with solver_lock():
                target = pq.run_ours_target(scenario_id=name, demand=demand, feasible_df=self.df,
                                            prev_state=previous.state, **kwargs)
            OUTDIR.joinpath("targets").mkdir(parents=True, exist_ok=True)
            cache.write_bytes(pickle.dumps(target))
        metrics = target.state.metadata.get("build_metrics", {})
        record = {"scenario_id": name, "variant": variant,
            "stage1_status": target.milp.get("status"), "stage2_status": metrics.get("status"),
            "stage1_sec": target.stage1_sec, "stage2_sec": target.stage2_sec,
            "stage1_optimality_proven": target.milp.get("optimality_proven"),
            "stage2_optimality_proven": metrics.get("optimality_proven"),
            "stage1_mip_gap": target.milp.get("mip_gap"), "stage2_mip_gap": metrics.get("mip_gap"),
            "stage2_random_objective_seed": metrics.get("random_objective_seed")}
        record["stage2_status"] = metrics.get("solver_status", metrics.get("status"))
        solves = self.cfg.setdefault("solves", [])
        previous_record = next((r for r in solves if r.get("scenario_id") == name and r.get("variant") == variant), None)
        if previous_record is None:
            solves.append(record)
        else:
            previous_record.update(record)
        self.flush()
        return target

    def run_case(self, round_no, demand, source_rounds, target_sw, sw_path, prev_demands):
        name = f"R{round_no}"
        targets = {"SW": target_sw}
        m1 = getattr(target_sw, "milp", {}) or {}
        m2 = target_sw.state.metadata.get("build_metrics", {})
        sw_record = {"scenario_id": f"frozen_{name}_SW", "variant": "SW",
            "role": "reused_frozen_section4_3_target", "source": sw_path,
            "stage1_status": m1.get("status"), "stage1_optimality_proven": m1.get("optimality_proven"),
            "stage1_sec": target_sw.stage1_sec, "stage1_mip_gap": m1.get("mip_gap"),
            "stage2_status": m2.get("solver_status", m2.get("status")),
            "stage2_optimality_proven": m2.get("optimality_proven"),
            "stage2_sec": target_sw.stage2_sec, "stage2_mip_gap": m2.get("mip_gap")}
        sw_record["stage2_status"] = m2.get("solver_status", m2.get("status"))
        solves = self.cfg.setdefault("solves", [])
        old = next((r for r in solves if r.get("scenario_id") == sw_record["scenario_id"]), None)
        if old is None:
            solves.append(sw_record)
        else:
            old.update(sw_record)
        self.flush()
        for variant in ("SW-delta", "SW-O", "SW-W-17", "SW-W-29", "SW-W-43"):
            targets[variant] = self.make_target(f"{name}_{variant}", demand, source_rounds[variant], variant)
        # SW-C shares the exact SW source and target; only capacity edges are removed.
        for variant in ("SW", "SW-delta", "SW-O", "SW-W-17", "SW-W-29", "SW-W-43", "SW-C"):
            actual = "SW" if variant == "SW-C" else variant
            transition = f"{name}_{variant}"
            if any(r.get("transition") == transition for r in self.rows):
                continue
            # evaluate includes the Stage 3 capacity-prefix Gurobi LP audit.
            # Lock only this case computation, after all cache reads are complete.
            with solver_lock():
                if variant == "SW-C":
                    row = self.evaluate_sw_c(transition, source_rounds["SW"], targets["SW"],
                                              prev_demands, demand, round_no)
                else:
                    row = self.evaluate(transition, "trace_refresh", actual, source_rounds[actual],
                                        targets[actual], prev_demands, demand, round_no=round_no,
                                        random_seed=actual.rsplit("-", 1)[1] if actual.startswith("SW-W-") else "")
            row["variant"] = variant
            if variant == "SW":
                row["source_provenance"] = sw_path
            self.flush()

    def run(self):
        import pandas as pd
        demand_df = pd.read_csv(INPUT / "demand.csv")
        workloads = list(pq.WORKLOADS)
        if len(demand_df) != 48 or list(demand_df["round"]) != list(range(48)):
            raise ValueError("Expected exactly R1-R48 (round indices 0-47)")
        demand_by_round = {int(row["round"]) + 1: {w: float(row[w]) for w in workloads}
                           for _, row in demand_df.iterrows()}
        OUTDIR.mkdir(parents=True, exist_ok=True)
        empty = empty_allocation()
        initial = pq.OursRound(result=empty, state=allocation_to_state(empty), milp={}, stage1_sec=0, stage2_sec=0)
        current = {v: initial for v in ("SW", "SW-delta", "SW-O", "SW-W-17", "SW-W-29", "SW-W-43")}
        for n in range(1, 49):
            sw, sw_path = self.sw_round(n)
            source_rounds = dict(current)
            source_rounds["SW"] = current["SW"]
            source_demands = {w: (0.0 if n == 1 else demand_by_round[n-1][w]) for w in workloads}
            self.run_case(n, demand_by_round[n], source_rounds, sw, sw_path, source_demands)
            current = {"SW": sw, **{v: pickle.loads((OUTDIR / "targets" / f"R{n}_{v}.pkl").read_bytes())
                                    for v in ("SW-delta", "SW-O", "SW-W-17", "SW-W-29", "SW-W-43")}}
            print(f"R{n}/48 complete", flush=True)
        self.cfg["complete"] = True
        self.flush()
        write_rows(OUTDIR / "results.csv", self.rows)
        (OUTDIR / "status.json").write_text(json.dumps({"complete": True, "rounds": 48,
            "rows": len(self.rows), "input": str(INPUT), "SW_cache": str(SW_DIR)}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.parse_args()
    base.extend_mock_physical_id_pool()
    Study().run()


if __name__ == "__main__":
    main()

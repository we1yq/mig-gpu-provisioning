"""Four-method chained target pilot on a pre-frozen mixed public trace."""
import json
import pickle
import time
import argparse
from pathlib import Path

import pandas as pd

import progressive_churn_simulation as c
from build_mixed_public_trace import OUT, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=OUT)
    args = parser.parse_args()
    source = args.input.resolve()
    result = source / "run"
    (result / "targets").mkdir(parents=True, exist_ok=True)
    demand = pd.read_csv(source / "demand.csv")
    meta = json.loads((source / "provenance.json").read_text())
    assert sha(source / "demand.csv") == meta["demand_sha256"]
    feasible = c.pq.build_feasible_option_df()
    options = c.pq.serving_options_from_df(feasible)
    feasible.to_csv(result / "feasible_options.csv", index=False)
    cfg = c.base_run_config(root=c.ROOT.parent, experiment="mixed_public_trace_pilot")
    cfg["trace_provenance"] = meta
    cfg["complete"] = False
    code_files = sorted((c.ROOT.parents[1] / "algorithms").rglob("*.py"))
    code_files += [Path(__file__), c.ROOT / "plan_quality_controlled.py", c.ROOT / "measured_multibatch_catalog.py"]
    cfg["code_sha256"] = {str(p.relative_to(c.ROOT.parents[1])): sha(p) for p in code_files}
    prior_config = result / "run_config.json"
    if prior_config.exists():
        old = json.loads(prior_config.read_text())
        assert old["trace_provenance"] == meta
        if "code_sha256" in old:
            assert old["code_sha256"] == cfg["code_sha256"], "Planner changed; use a new result directory"
    c.write_run_config(prior_config, cfg)
    previous = {m: c.empty_allocation(m+"_empty") for m in c.METHODS}
    state, prior_demand = None, c.zero_demand()
    epochs, similarities = [], []
    for row in demand.to_dict("records"):
        r = int(row["round"])
        d = {w: float(row[w]) for w in c.pq.WORKLOADS}
        checkpoint = result / "targets" / f"R{r+1}.pkl"
        if checkpoint.exists():
            saved = pickle.loads(checkpoint.read_bytes())
            assert saved["target_demand"] == d
            ours, targets = saved["ours"], saved["targets"]
        else:
            ours = c.pq.run_ours_target(scenario_id=f"mixed_R{r+1}", demand=d,
                                        feasible_df=feasible, prev_state=state)
            affinity = c.allocate_affinity_first_parvagpu(scenario_id=f"mixed_aff_R{r+1}", demand=d,
                        options=options, source_alloc=previous["affinity_first_parvagpu"])
            parva = c.allocate_parvagpu_mig(scenario_id=f"mixed_parva_R{r+1}", demand=d, options=options)
            parva = c.remap_target_gpu_ids(previous["parvagpu_mig"], parva, method="parvagpu_mig")
            jorm = c.plan_jormungandr_round(scenario_id=f"mixed_jorm_R{r+1}", demand=d, options=options,
                      source_alloc=previous["jormungandr"], source_demand=prior_demand,
                      workload_names=c.pq.WORKLOADS)
            jorm = c.remap_target_gpu_ids(previous["jormungandr"], jorm["target_allocation"], method="jormungandr")
            targets = dict(ours=ours.result, affinity_first_parvagpu=affinity, parvagpu_mig=parva, jormungandr=jorm)
            assert all(t.feasible for t in targets.values())
            checkpoint.write_bytes(pickle.dumps(dict(sources=previous, source_state=state, ours=ours,
                targets=targets, source_demand=prior_demand, target_demand=d)))
        cfg["solves"].append(c.solve_record(scenario_id=f"mixed_R{r+1}", role="chained_target", ours_round=ours))
        for method in c.METHODS:
            epochs.append(c.allocation_row(0, r, f"R{r+1}", "public trace", "trace", method, targets[method]))
            similarities.append(c.similarity_row(0, r, f"R{r+1}", "public trace", "trace", method,
                                                previous[method], targets[method]))
        previous, state, prior_demand = targets, ours.state, d
        c.write_csv(result / "epoch_allocations.csv", epochs)
        c.write_csv(result / "allocation_similarity.csv", similarities)
        c.write_run_config(result / "run_config.json", cfg)
        print(f"R{r+1}: " + ", ".join(f"{m}={targets[m].gpu_count}" for m in c.METHODS), flush=True)
    cfg["complete"] = True
    c.write_run_config(result / "run_config.json", cfg)


if __name__ == "__main__":
    main()

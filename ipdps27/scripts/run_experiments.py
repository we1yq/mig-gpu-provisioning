#!/usr/bin/env python3
"""Run offline paper experiments into a new directory, preserving saved results."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import _bootstrap as boot


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('experiment',choices=['target_quality','trace','joint','ablation','scalability','transitions','smoke'])
    ap.add_argument('--output',type=Path,required=True,help='new directory for this experiment')
    ap.add_argument('--minutes',choices=[30,60],type=int,default=30)
    args=ap.parse_args()
    if args.output.exists() and any(args.output.iterdir()):ap.error('--output must be new or empty; archived results are never resumed implicitly')
    out=boot.output(args.output)
    os.environ['SLICEWISE_RESULT_ROOT']=str(out)
    # Fail before any long experiment if the solver/license is unavailable.
    try:
        import gurobipy as gp
        with gp.Env(params={'OutputFlag':0}) as env:
            with gp.Model(env=env) as model:model.optimize()
    except Exception as exc:
        raise SystemExit('Gurobi and a valid license are required: '+str(exc))
    import plan_quality_controlled as pq
    recorded=boot.PACKAGE/'data/result'
    def invoke(name,*arguments):
        subprocess.run([sys.executable,str(boot.SHARED/(name+'.py')),*map(str,arguments)],env=os.environ,check=True,cwd=boot.PACKAGE)
    if args.experiment=='smoke':
        from industrial_transition_probe import industrial_scenarios
        scenarios,transitions=industrial_scenarios()
        _,_,src,tgt=transitions[0]
        df=pq.build_feasible_option_df()
        source=pq.run_ours_target(scenario_id='smoke_source',demand=scenarios[src],feasible_df=df,prev_state=None)
        target=pq.run_ours_target(scenario_id='smoke_target',demand=scenarios[tgt],feasible_df=df,prev_state=source.state)
        from migrant_core.transition_planner import effect_aware_dag
        plan=effect_aware_dag.run(source_state=source.state,target_state=target.state,src_arrival=scenarios[src],tgt_arrival=scenarios[tgt],workload_names=pq.WORKLOADS,stage_name='smoke',transition_demand_policy='min')
        result=dict(stage1_status=target.milp['status'],stage2_status=target.state.metadata['build_metrics']['solver_status'],gpu_count=target.result.gpu_count,actions=len(plan['executed_actions']))
        (out/'smoke.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
    elif args.experiment=='target_quality':invoke('industrial_transition_probe','--repeats','3')
    elif args.experiment=='trace':
        folder=out/'trace'/f'{args.minutes}min';folder.mkdir(parents=True)
        for n in ['demand.csv','provenance.json']:shutil.copy2(boot.PACKAGE/'data/input/trace'/f'{args.minutes}min'/n,folder/n)
        invoke('run_mixed_public_trace','--input',folder)
    elif args.experiment in ['joint','ablation']:
        # Match the original rerun: controlled variants share the frozen T0–T5 sources.
        import run_sections_4_4_4_5 as r
        import pickle
        from industrial_transition_probe import industrial_scenarios
        r.extend_mock_physical_id_pool()
        original=r.Run.target;frozen=recorded/'target_quality/targets'
        def target(self,name,demand,prev=None,delta=True,random_seed=None,logical=None,**extra):
            if name in {f'T{i}_source' for i in range(6)}:
                scenarios,transitions=industrial_scenarios()
                expected=next(scenarios[sk] for case,_,sk,_ in transitions if case==name[:-7])
                if demand!=expected or prev is not None:raise ValueError('Controlled source input differs')
                return pickle.loads((frozen/(name+'.pkl')).read_bytes())
            return original(self,name,demand,prev,delta,random_seed,logical,**extra)
        r.Run.target=target
        study=r.Run(out/('joint' if args.experiment=='joint' else 'ablation/controlled'))
        (study.run_joint if args.experiment=='joint' else study.run_ablation)();study.cfg['complete']=True;study.flush()
        if args.experiment=='ablation':
            shutil.copytree(recorded/'trace',out/'trace',ignore=shutil.ignore_patterns('run'))
            # Frozen SW trajectories provide paired inputs; ablated variants are recomputed.
            shutil.copytree(recorded/'trace/30min/run',out/'trace/30min/run')
            invoke('trace_refresh_audit','--window','all')
            invoke('trace_refresh_ablation');invoke('trace_refresh_factorial');invoke('trace_refresh_stage3_chain_supplement')
    elif args.experiment=='scalability':
        for phase in ['d1','d23']:invoke('run_scalability_final',phase)
    elif args.experiment=='transitions':
        # Safety and finite-pool experiments operate on the archived target/DAG inputs.
        for src,dst in [('target_quality','target_quality'),('trace','trace'),('ablation','ablation')]:shutil.copytree(recorded/src,out/dst)
        for module in ['audit_final_offline_transitions','run_e2_stage3_saturation','run_e2_required_headroom_20260929','run_e2_required_headroom_no_reuse_20260929','run_e2_trace_bridge_only_20261001']:invoke(module)
    print('Fresh results:',out)

if __name__=='__main__':main()

"""Checkpointed three-axis scalability study; plotting is separate."""
import argparse
import copy
import hashlib
import json
import pickle
import random
import time
from pathlib import Path

import pandas as pd
import run_sections_4_4_4_5 as shared
from scalability_pilot import enumerate_logical
from eval_run_metadata import base_run_config
from stage1_inputs import (STAGE1_CONTINUITY_OBJECTIVE, STAGE1_PREFER_FEWEST_SLICES,
    build_milp_warm_start_from_current_allocation, conservative_3g_option_dataframe)
import rerun_paths as rp

ROOT=Path(__file__).resolve().parent
OUT=rp.results('4.7','results/scalability_final/20260922')
SCALES=[8,16,32,64,128,256]
SCENARIOS={'balanced':('base_mix','scaled_mix'),
           'flexible_to_constrained':('flexible_heavy','constrained_heavy')}


def solve(name,demand,logical,physical,source=None):
    # Same Stage-1 inputs as pq.run_ours_target (the k8s planner): 3g options use
    # min(mu_3g, mu_4g) and Gurobi starts from the current allocation.  Stage 2
    # keeps the physical catalog's raw mu.
    names=list(demand)
    started=time.perf_counter()
    milp=shared.pq.solve_milp_gurobi_batch_unified(conservative_3g_option_dataframe(logical),[demand[w] for w in names],
        n_workloads=len(names),threads=8,seed=1,mip_gap=0,apply_option_pruning=False,
        current_workload_profile_counts=shared.pq.current_workload_profile_counts(source) if source else None,
        continuity_objective=STAGE1_CONTINUITY_OBJECTIVE,prefer_fewest_slices=STAGE1_PREFER_FEWEST_SLICES,
        warm_start_res=build_milp_warm_start_from_current_allocation(source,logical) if source else None)
    s1=time.perf_counter()-started
    if not milp.get('optimality_proven'):raise RuntimeError('Stage 1 '+str(milp.get('status')))
    started=time.perf_counter()
    state=shared.pq.build_target_state_from_milp(milp,prev_state=source,feasible_option_df=physical,
        workload_names=names,arrival_rate=[demand[w] for w in names],threads=8,seed=1,mip_gap=0)
    s2=time.perf_counter()-started
    if not state.metadata['build_metrics']['optimality_proven']:raise RuntimeError('Stage 2 not OPTIMAL')
    result=shared.pq.cluster_state_to_allocation_result(method='SW',scenario_id=name,state=state,
        runtime_sec=s1+s2,stage_runtime_sec={},metadata={})
    return shared.pq.OursRound(result=result,state=state,milp=milp,stage1_sec=s1,stage2_sec=s2)


def calibrate(demand,df,nominal):
    lo=0.;hi=1.
    history=[]
    stage1_df=conservative_3g_option_dataframe(df)
    def count(scale):
        m=shared.pq.solve_milp_gurobi_batch_unified(stage1_df,[scale*demand[w] for w in demand],
            n_workloads=len(demand),threads=8,seed=1,mip_gap=0,apply_option_pruning=False)
        assert m['optimality_proven']
        history.append({'scale':scale,'gpu':m['gpu_count']})
        return m['gpu_count']
    while count(hi)<nominal:hi*=2
    for _ in range(20):
        mid=(lo+hi)/2;g=count(mid)
        if g==nominal:return mid,history
        if g<nominal:lo=mid
        else:hi=mid
    return hi,history


def replicate(df,sd,td,copies):
    records=[];s={};t={};idx=0
    for widx,w in enumerate(sd):
        for j in range(copies):
            name=w if copies==1 else f'{w}_rep{j:02d}'
            s[name]=sd[w]/copies;t[name]=td[w]/copies
            for record in df[df.workload==w].to_dict('records'):
                records.append(dict(record,workload=name,w_idx=widx*copies+j,opt_idx=idx));idx+=1
    return pd.DataFrame(records),s,t


class Study:
    def __init__(self):
        OUT.mkdir(parents=True,exist_ok=True)
        self.rows=pd.read_csv(OUT/'results.csv').to_dict('records') if (OUT/'results.csv').exists() else []
        self.cross=json.loads((OUT/'crossovers.json').read_text()) if (OUT/'crossovers.json').exists() else []
        self.df=shared.pq.build_feasible_option_df()
        shared.extend_mock_physical_id_pool()
        config=base_run_config(root=ROOT.parent,experiment='4.7_scalability_final')
        config.update(scenarios=SCENARIOS,scales=SCALES,repeats=3,d2_counts=[7,14,28,56],
            d3_options=[1,2,4,8,'Full'],catalog_subset_seed=71,
            exhaustive_limit=300,exhaustive_scope='exact logical GPU minimum, memoized enumeration',
            exhaustive_stop_rule='three repeats at first timeout level; higher levels NOT_RUN',
            d3_physical_catalog='full',d2_split='equal per original workload; no adaptive jitter',
            source_timing_excluded=True,audit_timing_excluded=True,
            stage3_solver_variables=None,stage1_conservative_3g_mu=True,stage1_warm_start='current allocation',
            stage1_objective=[ 'gpu', STAGE1_CONTINUITY_OBJECTIVE, 'fewest_slices' if STAGE1_PREFER_FEWEST_SLICES else 'elastic', 'elastic' if STAGE1_PREFER_FEWEST_SLICES else 'remaining'])
        config['source_hashes']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT/'algorithm/ours/planner_engine/migrant_core').rglob('*.py')}
        (OUT/'protocol.json').write_text(json.dumps(config,indent=2))

    def save(self):
        if self.rows:shared.write_csv(OUT/'results.csv',self.rows)
        (OUT/'crossovers.json').write_text(json.dumps(self.cross,indent=2))

    def inputs(self,scenario,nominal):
        path=OUT/f'input_{scenario}_{nominal}.pkl'
        if path.exists():return pickle.loads(path.read_bytes())
        sk,tk=SCENARIOS[scenario]
        sd=shared.pq.demand_for(sk);td=shared.pq.demand_for(tk)
        scale,history=calibrate(td,self.df,nominal)
        inputs=dict(sd={w:v*scale for w,v in sd.items()},td={w:v*scale for w,v in td.items()},
                    scale=scale,calibration=history,logical=self.df,physical=self.df)
        path.write_bytes(pickle.dumps(inputs));return inputs

    def point(self,name,dimension,x,scenario,inputs):
        path=OUT/f'{name}_source.pkl'
        if path.exists():source=pickle.loads(path.read_bytes())
        else:
            try:source=solve(name+'_source',inputs['sd'],inputs['logical'],inputs['physical'])
            except RuntimeError as e:
                self.rows.append(dict(point=name,dimension=dimension,x=x,scenario=scenario,repeat=-1,error=str(e),valid=False))
                self.save();print(name,'SOURCE FAILED',e,flush=True);return
            path.write_bytes(pickle.dumps(source))
        (OUT/f'{name}_input.pkl').write_bytes(pickle.dumps(inputs))
        for repeat in range(3):
            if any(r.get('point')==name and r.get('repeat')==repeat for r in self.rows):continue
            print('START',name,repeat,flush=True)
            row=dict(point=name,dimension=dimension,x=x,scenario=scenario,repeat=repeat,
                workloads=len(inputs['td']),logical_options=len(inputs['logical']),physical_options=len(inputs['physical']),
                source_gpu=source.result.gpu_count,valid=False)
            try:
                target=solve(name,inputs['td'],inputs['logical'],inputs['physical'],source.state)
                s2m=target.state.metadata['build_metrics']
                row.update(target_gpu=target.result.gpu_count,stage1_sec=target.stage1_sec,stage2_sec=target.stage2_sec,
                    stage1_status=target.milp['status'],stage2_status=s2m['solver_status'],
                    target_instances=len(shared.pq.instance_records(target.result)),
                    unusable_fragments=shared.abl.unusable_fragment_slices(target.state),
                    target_min_capacity_ratio=shared.pq.service_rate_coverage(target.result,inputs['td'])[0])
                for stage,record in [('stage1',target.milp),('stage2',s2m)]:
                    for field in ['num_vars','num_constraints','node_count','gurobi_threads','gurobi_seed']:
                        row[stage+'_'+field]=record.get(field)
                # Persist successful target even if transition generation fails.
                (OUT/f'{name}_target_{repeat}.pkl').write_bytes(pickle.dumps(target))
                start=time.perf_counter()
                plan=shared.pq.effect_aware_dag.run(source_state=copy.deepcopy(source.state),
                    target_state=target.state,src_arrival=inputs['sd'],tgt_arrival=inputs['td'],
                    workload_names=list(inputs['td']),stage_name=name,transition_demand_policy='min')
                row['stage3_sec']=time.perf_counter()-start
                row['total_sec']=row['stage1_sec']+row['stage2_sec']+row['stage3_sec']
                (OUT/f'{name}_plan_{repeat}.pkl').write_bytes(pickle.dumps(plan))
                audit_start=time.perf_counter();audit=shared.audit_capacity_guards(plan)
                audit.pop('unguarded_witnesses')
                row.update(**audit,audit_sec=time.perf_counter()-audit_start,dag_valid=True,
                    reached_target=plan['reached_target'],dag_nodes=len(plan['phased_action_plan']['nodes']),
                    dag_edges=sum(len(n.get('dependsOn',[])) for n in plan['phased_action_plan']['nodes']),
                    actions=shared.pq.slicewise_paper_action_counts(plan['executed_actions'])['total_abstract_actions'])
                row['valid']=bool(row['reached_target'] and not audit['unguarded_action_count']
                    and row['unusable_fragments']==0 and row['target_min_capacity_ratio']>=1-1e-8)
            except (RuntimeError,ValueError) as e:row['error']=repr(e)
            self.rows.append(row);self.save()
            print('DONE',name,repeat,row.get('target_gpu'),row.get('total_sec'),row['valid'],row.get('error',''),flush=True)

    def d1(self):
        for scenario in SCENARIOS:
            for nominal in SCALES:
                self.point(f'D1_{scenario}_{nominal}','D1',nominal,scenario,self.inputs(scenario,nominal))

    def crossover(self):
        for scenario in SCENARIOS:
            stopped=False
            for nominal in SCALES:
                name=f'D1_{scenario}_{nominal}';inputs=self.inputs(scenario,nominal)
                source=pickle.loads((OUT/f'{name}_source.pkl').read_bytes())
                for repeat in range(3):
                    if not any(r['point']==name and r['repeat']==repeat and r['method']=='Affinity-first' for r in self.cross):
                        start=time.perf_counter()
                        target=shared.pq.allocate_affinity_first_parvagpu(scenario_id=name,demand=inputs['td'],
                            options=shared.pq.serving_options_from_df(self.df),source_alloc=source.result)
                        self.cross.append(dict(point=name,repeat=repeat,method='Affinity-first',status='COMPLETED',
                            gpu_count=target.gpu_count,elapsed_sec=time.perf_counter()-start,
                            target_min_capacity_ratio=shared.pq.service_rate_coverage(target,inputs['td'])[0]))
                        self.save()
                    old=next((r for r in self.cross if r['point']==name and r['repeat']==repeat and r['method']=='Logical exhaustive'),None)
                    if old is not None:continue
                    if stopped:
                        result=dict(method='Logical exhaustive',status='NOT_RUN_AFTER_TIMEOUT')
                    else:
                        print('ENUMERATE',name,repeat,flush=True)
                        result=enumerate_logical(self.df,inputs['td'],limit=300)
                    result.update(point=name,repeat=repeat)
                    self.cross.append(result);self.save()
                    print('ENUM DONE',name,repeat,result['status'],result.get('elapsed_sec'),flush=True)
                if any(r['point']==name and r['method']=='Logical exhaustive' and r['status']=='TIME_LIMIT' for r in self.cross):stopped=True

    def d23(self):
        inputs=self.inputs('balanced',32)
        for copies in [1,2,4,8]:
            df,sd,td=replicate(self.df,inputs['sd'],inputs['td'],copies)
            self.point(f'D2_W{7*copies}','D2',7*copies,'balanced',dict(sd=sd,td=td,logical=df,physical=df))
        rng=random.Random(71);ordered={}
        for w in inputs['td']:
            ids=list(self.df[self.df.workload==w].opt_idx);rng.shuffle(ids);ordered[w]=ids
        (OUT/'d3_option_order.json').write_text(json.dumps(ordered,indent=2))
        for k in [1,2,4,8,'Full']:
            ids=[idx for values in ordered.values() for idx in (values if k=='Full' else values[:k])]
            logical=self.df[self.df.opt_idx.isin(ids)].copy()
            self.point(f'D3_K{k}','D3',k,'balanced',dict(inputs,logical=logical,physical=self.df))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['d1','crossover','d23']);args=p.parse_args()
    s=Study();getattr(s,args.phase)()

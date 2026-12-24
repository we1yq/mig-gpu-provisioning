"""Eight-GPU preflight: staged planning and exact logical enumeration."""
import argparse
import json
import math
import pickle
import time
from functools import lru_cache
from itertools import combinations_with_replacement
from pathlib import Path

import run_sections_4_4_4_5 as shared
from migrant_core.target_materializer.templates import TEMPLATES, PROFILE_ORDER
from progressive_churn_simulation import allocate_affinity_first_parvagpu

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/scalability_pilot/20260922'


def enumerate_logical(df, demand, limit=300):
    started=time.perf_counter()
    deadline=started+limit
    def check():
        if time.perf_counter()>=deadline:raise TimeoutError
    index={p:i for i,p in enumerate(PROFILE_ORDER)}
    sizes=[7,4,3,2,1]
    workloads=[]
    for w,group in df.groupby('workload',sort=True):
        options=[(index[r.profile],float(r.mu)) for r in group.itertuples()]
        workloads.append((w,float(demand[w]),options))
    workloads.sort(key=lambda x:(len(x[2]),-x[1]*min(sizes[p]/mu for p,mu in x[2])))
    resource=[d*min(sizes[p]/mu for p,mu in options) for _,d,options in workloads]
    lower=max(1,math.ceil(sum(resource)/7-1e-9))
    upper=sum(math.ceil(d/max(mu for _,mu in opts)) for _,d,opts in workloads)
    examined=0; unique=0; g=lower

    @lru_cache(maxsize=200000)
    def feasible(widx,capacity):
        check()
        if widx==len(workloads):return ()
        if sum(n*s for n,s in zip(capacity,sizes))+1e-8<sum(resource[widx:]):return None
        _,need,opts=workloads[widx]
        if sum(capacity[p]*mu for p,mu in opts)<need-1e-8:return None
        remaining=list(capacity)
        counts=[0]*5
        def assign(j,provided):
            check()
            if provided>=need-1e-9:
                tail=feasible(widx+1,tuple(remaining))
                return (tuple(counts),)+tail if tail is not None else None
            if j==len(opts):return None
            if provided+sum(remaining[p]*mu for p,mu in opts[j:])<need-1e-8:return None
            p,mu=opts[j]
            bound=min(remaining[p],math.ceil(max(0,need-provided)/mu))
            for n in range(bound,-1,-1):
                remaining[p]-=n;counts[p]+=n
                result=assign(j+1,provided+n*mu)
                remaining[p]+=n;counts[p]-=n
                if result is not None:return result
            return None
        return assign(0,0)

    result=None;combination=None
    try:
        for g in range(lower,upper+1):
            seen=set()
            for combo in combinations_with_replacement(range(len(TEMPLATES)),g):
                check();examined+=1
                cap=tuple(sum(TEMPLATES[t][1][p] for t in combo) for p in range(5))
                if cap in seen:continue
                seen.add(cap);unique+=1
                result=feasible(0,cap)
                if result is not None:
                    combination=[TEMPLATES[t][0] for t in combo]
                    break
            if result is not None:break
        status='OPTIMAL' if result is not None else 'INFEASIBLE'
    except TimeoutError:
        status='TIME_LIMIT'
    return dict(method='Logical exhaustive',status=status,gpu_count=g if result is not None else None,
                elapsed_sec=time.perf_counter()-started,initial_lower_bound=lower,
                current_gpu_level=g,template_multisets_examined=examined,unique_capacities=unique,
                feasibility_states=feasible.cache_info().currsize,templates=combination,
                workload_order=[w for w,_,_ in workloads],profile_order=PROFILE_ORDER,
                solution_profile_counts=result,
                scope='Exact Stage-1 GPU objective only; no continuity objective or physical placement')


def staged():
    shared.extend_mock_physical_id_pool()
    OUT.mkdir(parents=True,exist_ok=True)
    df=shared.pq.build_feasible_option_df()
    sd={k:v*.32 for k,v in shared.pq.demand_for('base_mix').items()}
    td={k:v*.32 for k,v in shared.pq.demand_for('scaled_mix').items()}
    source=shared.pq.run_ours_target(scenario_id='pilot_source',demand=sd,feasible_df=df,prev_state=None)
    rows=[]
    for repeat in range(3):
        target=shared.pq.run_ours_target(scenario_id=f'pilot_{repeat}',demand=td,feasible_df=df,prev_state=source.state)
        start=time.perf_counter()
        plan=shared.run_stage3(transition_id='pilot',method='SW',source_state=source.state,
            target_state=target.state,source_demand=sd,target_demand=td)
        stage3=time.perf_counter()-start
        audit=shared.audit_capacity_guards(plan)
        audit.pop('unguarded_witnesses')
        metrics=target.state.metadata['build_metrics']
        row=dict(method='SliceWise',repeat=repeat,source_gpu=source.result.gpu_count,
            target_gpu=target.result.gpu_count,stage1_sec=target.stage1_sec,stage2_sec=target.stage2_sec,
            stage3_sec=stage3,total_sec=target.stage1_sec+target.stage2_sec+stage3,
            stage1_status=target.milp['status'],stage2_status=metrics['solver_status'],
            reached_target=plan['reached_target'],**audit,
            unusable_fragment_slices=shared.abl.unusable_fragment_slices(target.state),
            target_instances=len(shared.pq.instance_records(target.result)),
            actions=shared.pq.slicewise_paper_action_counts(plan['executed_actions'])['total_abstract_actions'],
            dag_nodes=len(plan['phased_action_plan']['nodes']),
            dag_edges=sum(len(n.get('dependsOn',[])) for n in plan['phased_action_plan']['nodes']))
        for name,record in [('stage1',target.milp),('stage2',metrics)]:
            for field in ['num_vars','num_constraints','node_count','gurobi_threads','gurobi_seed']:
                row[f'{name}_{field}']=record.get(field)
        rows.append(row)
        (OUT/f'plan_{repeat}.pkl').write_bytes(pickle.dumps(dict(source=source,target=target,plan=plan)))
        print(row,flush=True)
    shared.write_csv(OUT/'staged.csv',rows)
    options=shared.pq.serving_options_from_df(df)
    baseline=[]
    for repeat in range(3):
        start=time.perf_counter()
        result=allocate_affinity_first_parvagpu(scenario_id='pilot',demand=td,options=options,source_alloc=source.result)
        baseline.append(dict(method='Affinity-first + ParvaGPU residual',repeat=repeat,gpu_count=result.gpu_count,
            elapsed_sec=time.perf_counter()-start,service_min_ratio=shared.pq.service_rate_coverage(result,td)[0]))
    shared.write_csv(OUT/'affinity.csv',baseline)
    (OUT/'input.pkl').write_bytes(pickle.dumps(dict(df=df,source=source,source_demand=sd,target_demand=td)))
    (OUT/'protocol.json').write_text(json.dumps(dict(scenario='legacy T0 balanced scale-up',
        scale=.32,source_demand=sd,target_demand=td,catalog_options=len(df),
        threads=8,seed=1,mipgap=0,stage12_time_limit=None,source_timing_excluded=True,
        audit_timing_excluded=True,stage3_milp_size='N/A: graph construction, not a MILP'),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['staged','exhaustive']);args=parser.parse_args()
    if args.mode=='staged':staged()
    else:
        data=pickle.loads((OUT/'input.pkl').read_bytes())
        results=[]
        for repeat in range(3):
            result=enumerate_logical(data['df'],data['target_demand'])
            result['repeat']=repeat
            results.append(result)
        (OUT/'exhaustive_repeats.json').write_text(json.dumps(results,indent=2))
        print(results,flush=True)

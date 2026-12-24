"""Frozen-target Stage-3 strategy experiment; no allocation optimization."""
import copy
import hashlib
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import run_sections_4_4_4_5 as shared
from gpu_budget_frontier_joint import effect_aware_dag
from stage_contract_ablation import earliest_finish_times, modeled_capacity_deficit
from stage2_weighted_dag_makespan_legacy_t import node_weight

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / 'results/section4_5_final/20260922-physical-capacity-v2/plans'
OUT = ROOT / 'results/stage3_strategy/20260922'


def physical_peak(plan, weights, routes):
    finish = earliest_finish_times(plan, weights, routes)
    builder = effect_aware_dag.action_builder
    state = plan['initial_runtime_state']
    occupied = {effect_aware_dag.get_physical_id(state, gpu.gpu_id)
                for gpu in state.gpus if not builder._is_available_physical_gpu(gpu)}
    occupied.discard(None)
    # Occupancy begins at acquisition start and ends at return completion.
    events = defaultdict(list)
    for node in plan['phased_action_plan']['nodes']:
        effect = node.get('action', {}).get('physicalGpuEffect', {})
        if effect.get('type') not in {'acquire', 'release'}:
            continue
        end = finish[str(node['id'])]
        when = end - node_weight(node, weights, routes, 'median_model_aware') if effect['type'] == 'acquire' else end
        events[round(when, 9)].append((effect['type'], effect['physicalGpuId']))
    peak = len(occupied)
    timeline = [dict(time=0, occupied=len(occupied))]
    for when, changes in sorted(events.items()):
        # Reuse at a shared timestamp releases before reacquiring the device.
        for kind, pid in sorted(changes, key=lambda x: x[0] == 'acquire'):
            if kind == 'release':
                assert pid in occupied, (when, kind, pid)
                occupied.remove(pid)
            else:
                assert pid not in occupied, (when, kind, pid)
                occupied.add(pid)
        peak = max(peak, len(occupied))
        timeline.append(dict(time=when, occupied=len(occupied)))
    return peak, max(finish.values(), default=0), timeline


def main():
    shared.extend_mock_physical_id_pool()
    OUT.mkdir(parents=True, exist_ok=True)
    weights, routes, records = shared.empirical_action_weights()
    shared.write_csv(OUT/'weights.csv', records)
    rows = []

    def evaluate(path, group, repeats):
        payload = pickle.loads(path.read_bytes())
        case = path.name.removesuffix('_SW_SW.pkl')
        for repeat in range(repeats):
            for method, policy in [('SW', 'greedy'), ('Bridge-only', 'bridge_only')]:
                row = dict(case=case, group=group, repeat=repeat, method=method,
                           input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           source_gpu=payload['source'].result.gpu_count,
                           target_gpu=payload['target'].result.gpu_count)
                try:
                    plan = effect_aware_dag.run(
                        source_state=copy.deepcopy(payload['source'].state),
                        target_state=copy.deepcopy(payload['target'].state),
                        src_arrival=payload['source_demand'], tgt_arrival=payload['target_demand'],
                        workload_names=shared.pq.WORKLOADS, stage_name=case,
                        reconfiguration_policy=policy, transition_demand_policy='min')
                    (OUT/f'{case}_{method}_{repeat}.pkl').write_bytes(pickle.dumps(plan))
                    row['reached_target'] = plan['reached_target']
                    audit = shared.audit_capacity_guards(plan)
                    row.update({k:v for k,v in audit.items() if k != 'unguarded_witnesses'})
                    row['dag_valid'] = True
                    peak, cp, timeline = physical_peak(plan, weights, routes)
                    assert timeline[-1]['occupied'] == row['target_gpu'], 'Final device occupancy differs from target'
                    (OUT/f'{case}_{method}_{repeat}_occupancy.json').write_text(json.dumps(timeline, indent=2))
                    row.update(peak_gpu=peak, headroom=max(0, peak-max(row['source_gpu'],row['target_gpu'])),
                               weighted_critical_path_sec=cp,
                               **modeled_capacity_deficit(plan, weights, routes))
                    decisions = plan['final_plan']['candidate_decisions']
                    counts = Counter(d['chosenMode'] for d in decisions if d['type']=='reconfiguration')
                    for mode in ['partial_reconfiguration','in_place_reconfiguration','bridge_reconfiguration']:
                        row[mode] = counts[mode]
                    if policy == 'bridge_only':
                        assert counts['partial_reconfiguration'] == counts['in_place_reconfiguration'] == 0
                    actions = plan['executed_actions']
                    drains = [a for a in actions if a['type']=='wait_instance_drain']
                    row['drain_barriers'] = len(drains)
                    row['drained_placements'] = len({(a.get('physical_gpu_id'),str(a.get('slot')),a.get('workload')) for a in drains})
                    row['primitive_actions'] = len(actions)
                    row['total_actions'] = shared.pq.slicewise_paper_action_counts(actions)['total_abstract_actions']
                    row['signature'] = hashlib.sha256(json.dumps(plan['phased_action_plan'],sort_keys=True,default=str).encode()).hexdigest()
                    row['valid'] = bool(plan['reached_target'] and audit['unguarded_action_count']==0
                                        and row['modeled_min_capacity_ratio'] >= 1-1e-8)
                except (RuntimeError, ValueError, AssertionError) as exc:
                    row.update(valid=False, error=repr(exc))
                rows.append(row)
                shared.write_csv(OUT/'results.csv',rows)
                print(case, repeat, method, row.get('peak_gpu'), row.get('headroom'), row.get('valid'), row.get('error',''),flush=True)

    for i in range(6):
        evaluate(INPUT/f'T{i}_SW_SW.pkl','controlled',3)
    import pandas as pd
    controlled = pd.DataFrame(rows)
    first = controlled[controlled.repeat==0]
    paired = first.pivot(index='case',columns='method',values='headroom') if 'headroom' in first else None
    expand = bool(controlled.valid.all() and paired is not None and
                  (paired['Bridge-only'] != paired['SW']).any())
    if expand:
        for seed in [71,113,197,257,331]:
            for r in range(1,16):
                evaluate(INPUT/f's{seed}_R{r}_SW_SW.pkl','chained',1)
    config = dict(input=str(INPUT), schedule='ASAP unlimited parallelism',
                  physical_occupancy='acquire start through release completion; ties release before acquire',
                  chained_executed=expand, allocation_solves=0, repetitions=3,
                  strategy_only=True, timings='uncalibrated median model-aware',
                  physical_id_pool_size=4000,
                  planner_sha256=hashlib.sha256(Path(effect_aware_dag.__file__).read_bytes()).hexdigest())
    (OUT/'run_config.json').write_text(json.dumps(config,indent=2))


if __name__ == '__main__':
    main()

"""Independent saved-target transition audit; no allocation optimization."""
import copy
import json
import pickle
from pathlib import Path

import pandas as pd
import run_sections_4_4_4_5 as shared
from industrial_transition_probe import allocation_to_state
import rerun_paths as rp

BASE = rp.results('', 'results/final_offline_20260924')
OUT = BASE / 'transition_audit'
REPORT = rp.reports('transition_audit', 'reports/final_offline_20260924') / 'transition-audit.md'


def cases():
    # A paper rerun (rp.root() set) audits only the controlled 4.2 targets; the
    # 24h-trace targets are audited by trace_refresh_audit.py.
    for section in ['4.2'] if rp.root() else ['4.2', '4.3']:
        root = Path((BASE / section / 'latest_path.txt').read_text().strip())
        for path in sorted((root / 'targets').glob('*.pkl')):
            if path.stem.endswith('_source'):
                continue
            p = pickle.loads(path.read_bytes())
            if section == '4.2':
                entries = [(method, p['source'].state, state) for method, _, state, _ in p['targets']]
            else:
                entries = [(method,
                    p['source_state'] if method == 'ours' and p['source_state'] is not None
                    else allocation_to_state(p['sources'][method]),
                    p['ours'].state if method == 'ours' else allocation_to_state(target))
                    for method, target in p['targets'].items()]
            for method, source, target in entries:
                yield section, path.stem, method, source, target, p['source_demand'], p['target_demand']


def main():
    shared.extend_mock_physical_id_pool()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(OUT / 'results.csv', dtype={'section': str}).fillna('').to_dict('records') if (OUT / 'results.csv').exists() else []
    done = {(r['section'], r['case'], r['method']) for r in rows}
    for section, case, method, source, target, sd, td in cases():
        if (section, case, method) in done:
            continue
        row = dict(section=section, case=case, method=method, reached_target=False,
                   audit_passed=False, unguarded_action_count=None, error='')
        try:
            plan = shared.pq.effect_aware_dag.run(source_state=copy.deepcopy(source),
                target_state=copy.deepcopy(target), src_arrival=sd, tgt_arrival=td,
                workload_names=shared.pq.WORKLOADS, stage_name=f'{case}_{method}_audit')
            audit = shared.audit_capacity_guards(plan)
            row.update(reached_target=bool(plan['reached_target']),
                       unguarded_action_count=audit['unguarded_action_count'],
                       audit_passed=bool(plan['reached_target']) and audit['unguarded_action_count'] == 0)
        except Exception as exc:
            row['error'] = f'{type(exc).__name__}: {exc}'
        rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / 'results.csv', index=False)
        print(section, case, method, row['audit_passed'], row['error'], flush=True)
    frame = pd.DataFrame(rows)
    if rp.root() is None:
        assert len(frame) == 372, len(frame)
    summary = frame.groupby(['section', 'method']).agg(samples=('case', 'size'),
        reached=('reached_target', 'sum'), safe=('audit_passed', 'sum')).reset_index()
    summary.to_csv(OUT / 'summary.csv', index=False)
    failures = frame[~frame.audit_passed.astype(bool)]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text('# Independent Transition Audit\n\n'
        'Latest saved 4.2/4.3 inputs; default Stage 3; independent all-topological-prefix capacity audit. '
        'R1 initialization is included. No new allocation solves.\n\n'
        '```text\n' + summary.to_string(index=False) + '\n```\n\n'
        'A failure establishes a limitation or defect of this planner on the target, not theoretical '
        'target unreachability. Chained target-level metrics advance to each target irrespective of this audit.\n\n'
        + ('All audited plans reached their target with zero unguarded actions.\n' if failures.empty
           else '## Failures\n\n```text\n' + failures.to_string(index=False) + '\n```\n'))
    (OUT / 'validation.json').write_text(json.dumps(dict(records=len(rows),
        failed=len(failures), complete=True), indent=2))
    assert failures[failures.method == 'ours'].empty, 'SliceWise audit failed; inspect saved failures'


if __name__ == '__main__':
    main()

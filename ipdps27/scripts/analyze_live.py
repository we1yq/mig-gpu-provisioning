#!/usr/bin/env python3
"""Recompute the live-experiment aggregates from saved plans and requests."""
import argparse
import gc
from pathlib import Path
import _bootstrap as boot


def action_durations(run):
    import plot_live_execution_final_20260930 as original
    original.RUN=Path(run)
    rounds,records=original.load_actions()
    return original.action_plot_values(rounds,records)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--actions-only',action='store_true',help='fast check of Fig. 12; skip request records')
    args=ap.parse_args();out=boot.output(args.output)
    import pandas as pd
    import e1_analyze as ea
    data=boot.PACKAGE/'data/result/live'
    durations=action_durations(data/'slicewise');durations.to_csv(out/'action_durations.csv',index=False)
    print(durations.to_string(index=False),flush=True)
    if args.actions_only:return
    rows=[];details=[]
    slo={w:v+2 for w,v in ea.slo_ms().items()}
    tokens={w:(t+2,p) for w,(t,p) in ea.llm_token_slo_ms().items()}
    for name in ['slicewise','sw_c','alpha085']:
        run=data/name
        requests=ea.load_requests(run)
        metrics=ea.makespan_window_metrics(run,requests,slo,tokens)
        frame=pd.DataFrame(metrics);frame['method']=name;details.append(frame)
        for first in ([2,3] if name!='alpha085' else [3]):
            f=frame[(frame.window=='makespan') & frame.live_round.between(first,12)]
            offered=int(f.offered.sum());failed=int(f[['failed_outage_404','failed_overload','failed_other']].sum().sum());late=int(f.late_unadjusted.sum())
            rows.append(dict(method=name,rounds=f'R{first}–R12',offered=offered,failed=failed,late=late,
                failed_percent=100*failed/offered if offered else None,
                miss_percent=100*(failed+late)/offered if offered else None))
        del requests,metrics;gc.collect()
        print('Analyzed',name,flush=True)
    summary=pd.DataFrame(rows);summary.to_csv(out/'live_summary.csv',index=False)
    pd.concat(details,ignore_index=True).to_csv(out/'live_per_round.csv',index=False)
    print(summary.to_string(index=False),flush=True)
    import plot_e1_capacity_ledger_20261005 as cap
    cap.RESULTS=data
    capacities=[]
    for name,rounds in [('slicewise',list(range(2,13))),('sw_c',list(range(2,13))),('alpha085',list(range(3,13)))]:
        f=cap.ratios(name,rounds);f['method']=name;capacities.append(f)
    pd.concat(capacities,ignore_index=True).to_csv(out/'capacity_ratios.csv',index=False)
    print('Analysis written to',out)

if __name__=='__main__':main()

#!/usr/bin/env python3
"""Redraw paper result panels from the saved data; no solver or cluster needed."""
import argparse
import shutil
from pathlib import Path
import _bootstrap as boot


def save(fig,out,name):
    fig.savefig(out/(name+'.pdf'))
    fig.savefig(out/(name+'.png'),dpi=180)


def trace_frame(minutes):
    import pandas as pd
    import numpy as np
    import rerun_paths as rp
    p=rp.results('trace')/f'{minutes}min/run'
    a=pd.read_csv(p/'epoch_allocations.csv');b=pd.read_csv(p/'allocation_similarity.csv')
    f=a.merge(b,on=['method','round'],suffixes=('','_similarity'),validate='one_to_one').sort_values(['method','round'])
    assert len(f)==4*1440//minutes
    f['edits']=f.source_instances+f.target_instances-2*f.preserved_placements_mapped
    assert f.edits.ge(0).all()
    f['cumulative_edits']=f.groupby('method').edits.cumsum()
    f['preservation']=f.preserved_placements_mapped/f.source_instances.replace(0,np.nan)
    return f


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--only',choices=['profiling','demand','target_quality','trace','joint','ablation','scalability','live','all'],default='all')
    ap.add_argument('--output',type=Path)
    ap.add_argument('--results',type=Path,help='fresh result tree produced by run_experiments.py; default: archived data')
    args=ap.parse_args()
    out=boot.output(args.output)
    if args.results:
        import os
        os.environ['SLICEWISE_RESULT_ROOT']=str(args.results.resolve())
    import pandas as pd
    import matplotlib.pyplot as plt
    import rerun_paths as rp
    import half_column
    final=out/'figures';final.mkdir(exist_ok=True)
    names={}
    def copy(p,n):
        p=Path(p);assert p.is_file(),p
        shutil.copy2(p,final/n)
        png=p.with_suffix('.png')
        if png.exists():shutil.copy2(png,(final/n).with_suffix('.png'))
    def selected(n):return args.only in (n,'all')
    if selected('profiling'):
        data=pd.read_csv(boot.PACKAGE/'data/result/profiling/throughput.csv')
        for model,number,label in [('ResNet50','fig03a_resnet','ResNet50'),('Llama-3.2-3B','fig03b_llama','Llama-3.2-3B')]:
            rows=data[data.model==model]
            if rows.empty:raise ValueError('Missing profiling rows: '+model)
            fig,ax=plt.subplots(figsize=(3.35,1.8))
            for _,row in rows.iterrows():
                ax.plot([1,2,3,4,7],[float(row[p]) for p in ['1g','2g','3g','4g','7g']],marker='o',markersize=2,label=row['curve'])
            ax.set_xticks([1,2,3,4,7],['1g','2g','3g','4g','7g']);ax.set_ylabel('Throughput (req/s)');ax.set_title(label,fontsize=9)
            ax.legend(fontsize=5,ncol=3,frameon=False);fig.tight_layout();save(fig,final,number);plt.close(fig)
    if selected('demand'):
        d=pd.read_csv(rp.results('trace')/'30min/demand.csv')
        fig,ax=plt.subplots(figsize=(6.7,2.1))
        for w in d.columns:
            if w not in ['round','hour']:
                ax.plot(d['hour'],d[w]/d[w].mean(),linewidth=.8,label=w)
        ax.set_xlim(0,24);ax.set_xticks([0,6,12,18,24]);ax.set_xlabel('Relative hour');ax.set_ylabel('Normalized request rate')
        ax.legend(fontsize=5,ncol=4,frameon=False);fig.tight_layout();save(fig,final,'fig05_demand');plt.close(fig)
    if selected('target_quality'):
        import plot_section4_2_half_column as p
        p.main()
        for stem,n in [('gpu_count','fig06a_gpu_count.pdf'),('preservation','fig06b_preservation.pdf'),('legend','fig06_legend.pdf')]:copy(p.OUT/(stem+'.pdf'),n)
        import importlib, plot_sections_4_2_4_3
        importlib.reload(plot_sections_4_2_4_3)
    if selected('trace'):
        import report_section4_3_peak_trace as p
        frames={m:trace_frame(m) for m in [30,60]}
        ymax={c:max(f[c].max() for f in frames.values()) for c in ['gpu_count','cumulative_edits','total_fragment_slices']};ymax['preservation']=1
        summary=[]
        for minutes,f in frames.items():
            p.plot_panels(f,minutes,ymax)
            f.to_csv(out/f'trace_{minutes}min.csv',index=False)
            for method,g in f.groupby('method'):summary.append(dict(minutes=minutes,method=method,mean_gpus=g.gpu_count.mean(),edits=int(g.edits.sum())))
        pd.DataFrame(summary).to_csv(out/'trace_summary.csv',index=False)
        folder=half_column.folder('section4_3_peak_trace/30min/half_column')
        for s,n in [('gpu_count','fig07a_gpu_count.pdf'),('cumulative_edits','fig07b_edits.pdf'),('legend','fig07_legend.pdf')]:copy(folder/(s+'.pdf'),n)
    if selected('joint'):
        import report_sections_4_4_4_5 as p
        import report_multibatch_sections as formatting
        formatting.FIGURES=rp.figures('joint')
        p.save=formatting.save_panel
        plt=p.style.setup_matplotlib();p.plot_joint(pd.read_csv(rp.results('4.4')/'results.csv'),plt)
        copy(formatting.FIGURES/'section4_4_runtime.pdf','fig08_joint.pdf')
    if selected('ablation'):
        import plot_trace_refresh_4_5_paper as p
        p.main()
        for sub,prefix,panels in [('stage12','fig09',[('controlled_preservation','a_preservation'),('chained_cumulative_edits','b_edits')]),('stage3','fig10',[('headroom','a_extra_gpus'),('primitive_dag_chain','b_chain')])]:
            folder=half_column.folder('trace_refresh_section4_5_paper/'+sub)
            for s,n in panels:copy(folder/(s+'.pdf'),prefix+n+'.pdf')
            copy(folder/'legend.pdf',prefix+'_legend.pdf')
    if selected('scalability'):
        import plot_section4_7_paper as p
        folder=rp.figures('scalability');p.plot(rp.results('4.7'),folder)
        for s,n in [('D1','fig11a_gpu_similar.pdf'),('D1_flexible','fig11b_gpu_shift.pdf'),('D2','fig11c_workloads.pdf'),('D3','fig11d_options.pdf'),('legend','fig11_legend.pdf')]:copy(folder/(s+'.pdf'),n)
    if selected('live'):
        from analyze_live import action_durations
        data=action_durations(boot.PACKAGE/'data/result/live/slicewise')
        data.to_csv(out/'action_durations.csv',index=False)
        fig,ax=plt.subplots(figsize=(3.35,2.1));ax.barh(data.action,data.median_seconds,color='#EF767A',edgecolor='black',linewidth=.4)
        ax.invert_yaxis();ax.set_xlabel('Median action duration (s)');fig.tight_layout();save(fig,final,'fig12_actions');plt.close(fig)
    print('Redrawn figures:',final)
    print('Exact submitted-paper PDF assets remain in',boot.PACKAGE/'data/result')

if __name__=='__main__':main()

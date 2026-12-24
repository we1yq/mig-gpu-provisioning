"""Read completed artifacts; write Markdown and separate publication panels."""
import json
import pickle
import re
import hashlib
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import run_sections_4_4_4_5 as runner
import plot_progressive_churn_simulation as style
from write_sections_4_2_4_3_results import table

ROOT=Path(__file__).resolve().parent
A=ROOT/'results/section4_5_final/20260922-revised-v2'
J=ROOT/'results/section4_4_final/20260922-revised'
CAL=ROOT/'results/stage3_calibration/20260922'
COLORS={'SW':'#EF767A','Joint':'#8C6BB1','SW-delta':'#A692BC','SW-W':'#7C8791','SW-C':'#B67A91'}
LABELS={'SW':'SliceWise','Joint':'Joint','SW-delta':r'SW$-\Delta$','SW-W':'SW-W','SW-C':'SW-C'}
METHODS=['SW','SW-delta','SW-W','SW-C']

def decorate(fig,ax):
    ax.grid(axis='y',color='#D9DEE8',linewidth=.5);ax.set_axisbelow(True)
    for s in ['top','right']:ax.spines[s].set_visible(False)
    fig.subplots_adjust(left=.18,right=.98,bottom=.22,top=.79)
    ax.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,1.32),frameon=False,
              fontsize=6.5,handlelength=.85,columnspacing=.65,handletextpad=.3)

def save(fig,name,plt):
    style.save_fig(fig,ROOT/'figures'/name,plt)

def load_ablation():
    d=pd.read_csv(A/'results.csv')
    # Recover allocation-only metrics even for plans that contain cycles.
    for idx,row in d.iterrows():
        if row.dag_valid:
            continue
        p=pickle.loads((A/'plans'/f'{row.transition}_{row.method}.pkl').read_bytes())
        sim=runner.pq.allocation_similarity(p['source'].result,p['target'].result)
        ns=len(runner.pq.instance_records(p['source'].result)); nt=len(runner.pq.instance_records(p['target'].result))
        d.loc[idx,'preserved_placements']=sim['preserved_placements']
        d.loc[idx,'preservation_rate']=sim['preserved_placements']/max(ns,1)
        d.loc[idx,'placement_edits']=ns+nt-2*sim['preserved_placements']
    d['case']=d.transition.str.extract(r'^(T\d+|s\d+_R\d+)')[0]
    minima=d[d.method=='SW'].set_index('case').target_gpu_count
    d['gpu_ratio']=d.target_gpu_count/d['case'].map(minima)
    d['stage3_valid']=d.dag_valid & d.reached_target.fillna(False).astype(bool)
    # Timing and ledger diagnostics from incomplete plans are not successful outcomes.
    for c in ['weighted_critical_path_sec','modeled_capacity_deficit_sec','modeled_min_capacity_ratio','unguarded_action_count','temporary_gpu','total_actions']:
        d.loc[~d.stage3_valid,c]=np.nan
    d.to_csv(A/'analysis_rows.csv',index=False)
    return d

def plot_ablation(d,plt):
    from matplotlib.ticker import PercentFormatter
    specs=[('gpu_ratio','Target GPUs / G*','gpu_ratio'),('preservation_rate','Workload preservation','preservation'),
           ('placement_edits','Placement edits','edits'),('unguarded_action_count','Unguarded actions','unguarded'),
           ('modeled_capacity_deficit_sec','Modeled deficit (s)','deficit_diagnostic')]
    for col,label,stem in specs:
        fig,ax=plt.subplots(figsize=(3.35,1.78))
        for mi,m in enumerate(METHODS):
            sub=d[d.method==m]
            values=[sub[sub.group==g][col].mean() for g in ['controlled','chained']]
            positions = np.arange(2)+(mi-(len(METHODS)-1)/2)*.18
            ax.bar(positions,values,width=.18,color=COLORS[m],label=LABELS[m],edgecolor='black',linewidth=.24)
            if m=='SW-W':
                ranges=[]
                for g in ['controlled','chained']:
                    means=sub[sub.group==g].groupby('random_seed')[col].mean()
                    ranges.append((means.min(),means.max()))
                ax.errorbar(positions,values,
                    yerr=np.array([[max(0,v-lo) for v,(lo,hi) in zip(values,ranges)],[max(0,hi-v) for v,(lo,hi) in zip(values,ranges)]]),
                    fmt='none',ecolor='black',elinewidth=.6,capsize=2)
        ax.set_xticks([0,1],['Controlled','Chained']);ax.set_ylabel(label,labelpad=1)
        if col=='preservation_rate':ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylim(0,1)
        else:ax.set_ylim(0,max(.01,ax.get_ylim()[1])*1.12)
        decorate(fig,ax);save(fig,'section4_5_'+stem,plt)

def plot_joint(d,plt):
    from matplotlib.ticker import NullLocator
    sub=d[d.group=='scaling'].copy()
    if sub.empty:return
    # Single-column, wide panel: keep the full column width while reducing
    # vertical footprint in the paper.
    fig,ax=plt.subplots(figsize=(3.35,1.15))
    for method in ['SW','Joint']:
        s=sub[sub.method==method].copy();s['scale']=s['target_gpu_count'].astype(int);s=s.sort_values('scale')
        ax.plot(s.scale,s.target_solve_sec,color=COLORS[method],label='SliceWise (Stage 1+2)' if method=='SW' else LABELS[method],linewidth=1.45,linestyle='-' if method=='SW' else '--')
        timed=s[s.solver_status!='OPTIMAL']
        ax.scatter(timed.scale,timed.target_solve_sec,marker='^',color=COLORS[method],s=22,zorder=5)
    # The x axis is the GPU count of the target, identical for SW and Joint.
    scales = sorted(sub['target_gpu_count'].astype(int).unique())
    assert len(scales) == sub['case'].nunique(), 'SW and Joint targets differ in GPU count'
    ax.set_xscale('log', base=2)
    ax.set_yscale('log');ax.set_yticks([.1,1,10,100]);ax.yaxis.set_minor_locator(NullLocator());ax.set_xticks(scales,[str(n) for n in scales]);ax.xaxis.set_minor_locator(NullLocator());ax.set_xlabel('Target GPUs',labelpad=1);ax.set_ylabel('Target planning time (s)',labelpad=1)
    decorate(fig,ax)
    fig.subplots_adjust(left=.15,right=.995,bottom=.24,top=.96)
    ax.legend(ncol=2, loc='upper left', bbox_to_anchor=(.015, .985),
              borderaxespad=0, frameon=False, fontsize=6.5,
              handlelength=1.2, columnspacing=.8, handletextpad=.3)
    save(fig,'section4_4_runtime',plt)

def main():
    for folder in [A,J]:
        config_path=folder/'run_config.json'
        cfg=json.loads(config_path.read_text())
        for rec in cfg['solves']:
            if rec.get('role')=='joint':
                passes=rec.get('objective_passes',[])
                if passes:
                    rec['terminal_mip_gap']=passes[-1]['mip_gap']
                    rec['terminal_gap_source']='last MULTIOBJ objective callback'
            else:
                for stage in ['stage1','stage2']:
                    if rec.get(stage+'_optimality_proven'):
                        rec[stage+'_terminal_mip_gap']=0.0
                        rec[stage+'_gap_source']='OPTIMAL with configured MIPGap=0; multiobjective gap attribute may be unavailable'
                name=rec.get('scenario_id','')
                cache=folder/'targets'/(name+'.pkl')
                if cache.exists():
                    target=pickle.loads(cache.read_bytes())
                    meta=target.state.metadata.get('build_metrics',{})
                    rec['stage2_objective_mode']=meta.get('objective_mode')
                    rec['stage2_random_objective_seed']=meta.get('random_objective_seed')
                    if meta.get('random_objective_seed') is not None:
                        rec['stage2_objective']=['random_linear']
                        rec['stage1_reused']=True
        cfg['report_code_sha256']={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['run_sections_4_4_4_5.py','capacity_guard_audit.py','report_sections_4_4_4_5.py']}
        config_path.write_text(json.dumps(cfg,indent=2,sort_keys=True)+'\n')
    plt=style.setup_matplotlib()
    d=load_ablation(); plot_ablation(d,plt)
    j=pd.read_csv(J/'results.csv') if (J/'results.csv').exists() else pd.DataFrame()
    scenarios, transitions=runner.industrial_scenarios()
    scenario_section=('## 场景与输入\n\nT0–T5 是受控合成转换，不是生产集群追踪数据。每个 source 从空集群构造后冻结，双方接收相同 source 和 target demand。\n\n'+
        table(pd.DataFrame(transitions,columns=['case','meaning','source_demand','target_demand']))+
        '\n\n各 demand 向量（与共享 serving-option catalog 的吞吐单位一致）：\n\n'+
        table(pd.DataFrame.from_dict(scenarios,orient='index').rename_axis('demand_name').reset_index())+
        '\n\n链式使用既有 `generate_churn_sequence`，seeds 71/113/197/257/331，各15个 demand points；共享初始化后，各变体独立携带自己的 target。完整输入保存在 plans 的 source_demand/target_demand 字段。场景构造与四方法主实验见 [4.2–4.3 完整记录](4.2-4.3-results.md)。')
    if not j.empty:
        for idx,row in j[j.method=='Joint'].iterrows():
            passes=json.loads(row.objective_passes) if isinstance(row.get('objective_passes'),str) else []
            if passes and pd.isna(row.mip_gap):
                j.loc[idx,'mip_gap']=passes[-1]['mip_gap']
                j.loc[idx,'gap_objective_pass']=passes[-1]['objective_count']
        catalog=runner.pq.build_feasible_option_df()
        for idx,row in j[j.method=='Joint'].iterrows():
            artifact=J/'plans'/f'{row.transition}_Joint.pkl'
            if not artifact.exists():continue
            p=pickle.loads(artifact.read_bytes())
            logical=Counter(); ambiguous=False
            for gpu in p['target'].state.real_gpus():
                for inst in gpu.instances:
                    if inst.workload is None:continue
                    options=catalog[(catalog.workload==inst.workload)&(catalog.batch==inst.batch)&np.isclose(catalog.mu,inst.mu,rtol=0,atol=1e-8)]
                    options=options[options.profile.map(lambda profile: profile==inst.profile or (profile=='3g' and inst.profile=='4g'))]
                    profiles=set(options.profile)
                    if len(profiles)!=1:ambiguous=True;break
                    logical[(inst.workload,next(iter(profiles)))]+=1
            if ambiguous:
                j.loc[idx,'pair_overlap']=np.nan;j.loc[idx,'pair_to_exact']=np.nan
                continue
            source=Counter(runner.pq.current_workload_profile_counts(p['source'].state))
            overlap=sum((source & logical).values())
            j.loc[idx,'pair_overlap']=overlap
            j.loc[idx,'pair_to_exact']=row.preserved_placements/overlap if overlap else np.nan
            j.loc[idx,'pair_overlap_basis']='logical_recovered_from_catalog'
        j.to_csv(J/'analysis_rows.csv',index=False)
    if not j.empty:plot_joint(j,plt)
    columns=['gpu_ratio','logical_l1','target_instances','preservation_rate','placement_edits','total_actions',
             'weighted_critical_path_sec','temporary_gpu','unguarded_action_count','modeled_capacity_deficit_sec','modeled_min_capacity_ratio']
    means=d.groupby(['group','method'])[columns].mean().reset_index()
    means.to_csv(A/'aggregate_means.csv',index=False)
    parts=['# 4.4–4.5 完整实验记录',
    '## 协议与实现\n\n离线 Apple M1 / 16 GB / arm64，Gurobi 13.0.1，Threads=8，Seed=1，MIPGap=0。Stage 1/2 仅 OPTIMAL，无时限；Joint 每次 TimeLimit=1800 s。目标字典序由 Gurobi hierarchical multi-objective 实现。Stage 1 保留全部可行 option；Stage 2 W-only，fragment-free layout，3g→4g 兼容；Stage 3 min(source demand,target demand)。本轮没有操作集群。\n\n编号沿用最新 R1–R15，其中 R1 初始化。4.5 按修订计划排除初始化，统计 R2–R15；与 4.3 最新累计 edits 包含初始化的口径不同。\n\nSW 保持 #EF767A；Joint #8C6BB1；SW−Δ #A692BC；SW−W #7C8791；SW−C #B67A91。没有复用 Affinity/Parva/Jorm 的黄色、绿色、蓝色。独立 PDF/PNG，沿用原绘图字体、单栏宽度和 tight 裁边；LaTeX 拼版。',
    '## P1：动作时长模型对照\n\n原实机 round_summary 是两次运行逐轮取最大 makespan，不是五个单独新实测。保存了 target 和 action statuses，未找到这五轮完整原 DAG；本次从保存的 target 重建 DAG。四个非空轮次节点数与动作类型集合一致，但不能据此证明每条依赖边与原执行完全相同。近空操作轮次实测约 0.018 s，重建却产生 58 个节点，属于不可比样本。\n\n'+table(pd.read_csv(CAL/'five_round_summary.csv')),
    '四个非空轮次的平均绝对误差约 10.05 s，相对误差约 42.8%–60.3%，模型均低估。校准未通过，因此后文 CP/deficit 只是未校准的模型诊断，不能称实测、可靠秒级预测或最坏情况上界。建模时长含这些实测样本，亦不是独立 holdout 校准。',
    '## P2：无权重容量保护检查\n\n对每个减容动作 a 和受影响 workload，求所有合法拓扑前缀中、a 刚完成时的最低容量。强制 a 与祖先完成、后继未完成；其他节点的完成集合必须向依赖闭合。用 minimum-weight closed-set 的连续 LP 求解，其可行多面体为整数；计入初始余量、并行减容和全部强制生产容量。最低容量低于 committed demand 的动作计为 unguarded。无需动作时长。它比只检查是否存在一条 producer 路径更完整。\n\n依赖 planner 的 producesCapacity/consumesCapacity 标注，因此发现的是该容量效应模型下的缺少保证。已用五个手工安全/不安全例子和环路例子验证；每个违规保存 witness prefix。',
    '## 4.4 Staged versus Joint\n\nJoint 保留全部 batch options，与 staged 共用可行 option 表、合法物理 layout 和 3g→4g 规则；目标仅 min GPU → max exact preservation。候选 GPU 池至少 G*+3（也包含全部 source IDs），不加 G≤G* 约束。候选池本身仍是有限建模域；所谓无 GPU 上限指没有另加目标数量约束。\n\n受控 T0–T5 每个 source 冻结后重复三次；规模 S8/S16/S32/S64 使用 base→scaled 的既定比例。仅 OPTIMAL 行进入 oracle 质量比较。超时 incumbent 和 gap 单列。运行时间图为 Stage 1+2 / Joint target 求解时间；Stage 3 规划与含它的总时间另存 CSV。']
    if not j.empty:
        cols=[c for c in ['case','repeat','method','target_gpu_count','preservation_rate','pair_overlap','physical_pair_overlap','pair_to_exact','target_solve_sec','total_planning_sec','solver_status','mip_gap','node_count','joint_nodes','weighted_critical_path_sec','total_actions','service_min_ratio','unusable_fragment_slices'] if c in j]
        parts += ['### 全部受控与规模结果\n\n'+table(j[cols]),'### Joint 每层目标的终止状态与 gap\n\n'+table(j[j.method=='Joint'][[c for c in ['case','repeat','solver_status','objective_passes'] if c in j]])]
        quality=j[(j.group=='controlled')&(j.solver_status=='OPTIMAL')]
        parts += ['### 受控三次重复汇总\n\n'+table(quality.groupby(['case','method'])[['target_gpu_count','preservation_rate','target_solve_sec']].median().reset_index())]
        paired=quality.groupby(['case','method'])[['preservation_rate','target_solve_sec']].median().unstack()
        compact=quality.groupby(['case','method'])[['target_gpu_count','preservation_rate','target_solve_sec']].median().unstack()
        compact.columns=[f'{method} {metric}' for metric,method in compact.columns]
        parts.append('### 正文六行比较表\n\nPreservation 为比例；runtime 为三次中位数（秒）。\n\n'+table(compact.reset_index()))
        if {'SW','Joint'} <= set(paired.preservation_rate.columns):
            gain=100*(paired.preservation_rate.Joint-paired.preservation_rate.SW).mean()
            speed=(paired.target_solve_sec.Joint/paired.target_solve_sec.SW).median()
            parts.append(f'受控结果：两方法最小 GPU 数一致；Joint 平均 preservation 增加 {gain:.2f} 个百分点。逐场景 target 规划加速比的中位数为 {speed:.1f}x。三次重复的完整物理 target（含 GPU/slot/profile/workload/batch/mu）完全相同；没有因重复不一致触发单线程重跑。T1 logical overlap→exact：SW 37→26、Joint 33→28；T5：SW 44→38、Joint 41→40。说明逻辑 overlap 数量本身并不足以决定物理可实现的保持量。')
        parts += ['MIPGap 多目标模型的全局属性可能不可读；此处使用 MULTIOBJ callback 记录的最后一层 objective incumbent/bound 计算终止 gap，并保留各层信息。不能把不同目标层的 gap 混成一个资源最优性结论。当前 workload catalog 恰有 31 个 option、31 个 workload/profile 对，因此移除 Joint 的 batch 压缩分支是协议对齐，不改变这次输入的实际 option 数。\n\n逻辑 pair overlap 对两方法都按 serving option 的 profile 计算，Joint 从保存 target 的 workload/batch/mu 与 catalog 唯一匹配恢复。另保存 physical pair overlap，不混用两种口径。']
        parts += ['### 规模结果的解释\n\nS8/S16/S32/S64 的 Joint 均为 OPTIMAL，未触发 1800 s 上限，因此没有观察到超时边界。S32 约 237.14 s、96,009 个节点；S64 约 133.26 s、29,341 个节点。规模更大不保证分支定界更难，不应强行拟合单调运行时间趋势。对应 SliceWise 约 0.104 s 和 0.191 s。规模点只运行一次，未估计跨运行时长方差。']
    parts += ['## 4.5 Stage-contract ablation\n\n三个阶段不能直接移除：没有 Stage 1 就没有逻辑目标，没有 Stage 2 就没有物理分配。实验移除各阶段的契约。\n\n| Variant | 改动 |\n|---|---|\n| SW | 完整 pipeline |\n| SW−Δ | 仅关闭 Stage-1 logical L1 tie-break |\n| SW−W | Stage-2 相同可行域，随机线性目标；系数 seeds 17/29/43，Gurobi Seed 仍为 1 |\n| SW−C | 相同 SW target/action multiset，移除 capacity producer 依赖，保留 resource/reuse 顺序 |\n\nSW−W 是随机目标选出的最优可行解，不是对所有可行解均匀采样。受控场景严格复用 SW Stage-1 输出；链式下每个 seed/变体继承自己的 target，因此后续 Stage 1 输入和输出可以不同。共享同一冷启动初始化。即使某轮 Stage 3 失败，链式 target-level 实验仍按目标推进；不能据此声称整条序列实际可执行。',
    '### 指标矩阵（均值）\n\nAllocation 指标包含全部样本；动作、安全、时间诊断仅对无环且到达 target 的计划计算，失败数见后表。SW−W 三个随机物化 seed 等权。\n\n'+table(means),
    'Critical path is reported for completeness; it is not controlled by allocation-level objectives. 本次 P1 未通过，不应将该列当作可靠的实际迁移时间。',
    '### 执行失败与账本异常\n\n'+table(d.groupby(['group','method']).agg(samples=('method','size'),valid_plans=('stage3_valid','sum'),acyclic_plans=('dag_valid','sum'),unguarded_transitions=('unguarded_action_count',lambda x:int((x>0).sum()))).reset_index()),
    table(d[(~d.stage3_valid)|((d.method!='SW-C')&(d.unguarded_action_count>0))][['transition','method','random_seed','dag_valid','reached_target','unguarded_action_count','modeled_min_capacity_ratio']]),
    'SW 的三个异常位于 seed197 R9/R15、seed331 R9。目标保留的同一物理 profile/workload/batch 被赋予更高 mu，但 DAG 无对应容量更新。例如 seed197 R9：GPU38 的 4g ViT 从 mu=192.926491 变成 250.912796，batch 同为 64；动作账本删去另一个 1g 后为 645.303848，低于需求 650，而 target 计算为 703.290153。当前不能声称 SW 零违规，也不能由此直接断言真实集群发生相同幅度亏空，需要修复/统一 capacity-effect 语义后重验。',
    '### 按 seed 的链式累计量\n\n'+table(d[d.group=='chained'].groupby(['trace_seed','method','random_seed'],dropna=False)[['target_gpu_count','placement_edits','target_instances']].sum().reset_index()),
    '### 全部逐场景记录\n\n'+table(d[['transition','method','trace_seed','random_seed',*columns,'dag_valid','reached_target']]),
    '## 安全性与结论边界\n\n不能预设“删除契约只损失自身指标且没有任何改善”。CP 删除边后可以缩短；某些 SW−Δ placement 指标也可能变好，需按表报告。Logical L1 恒等式逐行已检查，但它只是代数恒等式，不能证明去掉 delta 后实例数必然增加。\n\n容量效应发生在 route deactivate/activate，而非 Pod delete/create 的结束。当前模拟在这些动作结束时记账；Go executor deactivate 调用 draining 接口，因此实际生效点位于请求发出到成功返回之间。模型尚未覆盖这个区间，也未校准容量亏空。ASAP 无限并行不是 deficit 的可证明最坏调度，因此本文不把 deficit 称为上界。\n\n本次 SW 的 6 个受控、70 个链式计划已接受新审计；这不等于对 4.2 所有 72 个 target 和 4.3 四方法所有转换的审计。原始 4.2/4.3 结果未保存完整 target/DAG，不能将这些新样本冒充全部原样本。',
    f'## Artifact\n\n4.4：`{J.relative_to(ROOT.parent)}`\n\n4.5：`{A.relative_to(ROOT.parent)}`\n\n每个目录有 run_config.json、results.csv、保存的 targets 和 plans。P2 witness 另存 JSON。`analysis_rows.csv` 修复失败样本的 allocation-only 统计并屏蔽无效执行诊断。所有原始失败仍保留。']
    for name in ['section4_4_runtime','section4_5_gpu_ratio','section4_5_preservation','section4_5_edits','section4_5_unguarded','section4_5_deficit_diagnostic']:
        parts.append(f'- [{name}.pdf](../figures/{name}.pdf)')
    parts.append('4.5 主图四个 panel 分别是 GPU ratio、preservation、edits、unguarded actions；deficit 单独给补充诊断图，因为校准未通过，避免把它与无权重安全计数混在双轴中。')
    parts.append('注意：矩阵的 mean min-capacity-ratio 不能代替全局最低值。每方法全局最低值：\n\n'+table(d.groupby('method').modeled_min_capacity_ratio.min().reset_index()))
    parts.append('安全检查的两个指标不能互相替代：SW 的三条账本异常在最后事件后出现，而原积分器只积分相邻事件之间的时间，因此 deficit seconds 仍为零。零积分不能据此解释为零违规；P2 witness 和最低容量比明确保留异常。\n\nSW−C 共 42/76 个有效计划出现无保护减容与正的建模亏空。SW−Δ 的 target instance 数在 76 次比较中增加 47 次、相同 9 次、减少 20 次；平均增加不代表逐场景单调增加。受控 edits 平均增加 5.24%，链式增加 20.21%。')
    safety=ROOT/'results/section4_2_4_3_safety/20260922'
    if (safety/'results.csv').exists():
        audit=pd.read_csv(safety/'results.csv')
        audit['valid']=audit.dag_valid.fillna(False)&audit.reached_target.fillna(False)
        complete=json.loads((safety/'run_config.json').read_text()).get('complete',False)
        audit_metrics=audit.copy()
        audit_metrics.loc[~audit_metrics.valid,['unguarded_action_count','modeled_min_capacity_ratio']]=np.nan
        summary=audit_metrics.groupby(['group','method']).agg(samples=('method','size'),valid_plans=('valid','sum'),
            unguarded_transitions=('unguarded_action_count',lambda x:int((x>0).sum())),
            minimum_capacity_ratio=('modeled_min_capacity_ratio','min')).reset_index()
        parts.append('## 4.2/4.3 输入再生成安全审计\n\n'+
            f'完成状态：{complete}，已记录 {len(audit)} / 372 个样本（受控72，链式300，包含初始化）。'+
            '原实验未保存所有完整 target，因此本项从相同输入再生成，不能称为对原文件逐字节复验。受控核对 GPU/实例数/保持数；链式仅核对已保存 GPU 数，指标一致不证明布局完全相同。\n\n'+table(summary))
        for col in ['matches_saved_target_metrics','matches_saved_gpu_count']:
            values=audit[col].dropna()
            parts.append(f'`{col}`：{int(values.astype(bool).sum())}/{len(values)} 匹配。')
        failures=audit[(~audit.valid)|(audit.unguarded_action_count.fillna(0)>0)]
        parts.append('### 审计异常\n\n'+table(failures[[c for c in ['transition','method','dag_valid','reached_target','unguarded_action_count','modeled_min_capacity_ratio','stage3_error'] if c in failures]]))
        parts.append('Stage 3 主动拒绝的 blocked plan 和 reached_target=False 都按失败保留，不赋予零违规结论；汇总最低容量比及违规数仅覆盖有效计划。原始未完成计划的数值只留作排查。链式仍以 target 推进，因此这是 target-level 诊断而非成功执行轨迹。审计输入、失败信息与 witness 保存在 `'+str(safety.relative_to(ROOT.parent))+'`。')
    parts.insert(2,scenario_section)
    parts.append('## 复现入口\n\n实验生成与绘图分离：`eval/run_sections_4_4_4_5.py` 生成主实验结果，`eval/calibrate_stage3_offline.py` 做时长对照，`eval/validate_saved_experiment_inputs.py` 做四方法输入再生成审计。`eval/report_sections_4_4_4_5.py` 只读取保存结果生成本文与独立图片，无需重跑 MILP。\n\n本轮改动位于 eval；未修改 k8s-extension-go 正式 planner，也未执行真实集群动作。实验前备份在 `backups/20260922-e44-e45/`。')
    parts.append('运行时间的复现边界：固定 Threads/Seed 不会使 wall-clock 时间固定。本轮没有记录后台 CPU 负载或机器热状态；受控场景报三次中位数，规模点仅一次，因此规模曲线没有运行间方差估计。相同物理 target 的三次复现也不等于所有硬件/求解器版本都必然选出相同最优解。')
    parts.insert(3,'## 指标口径\n\n'+
        '- Preservation = exact preserved workload placements / source workload placements，同一受控输入共享分母。\n'+
        '- Placement edits = source instances + target instances − 2 × preserved instances；是创建/删除 placement 的结构性计数，不等于迁移次数、Pod 命令数或并行执行时间。\n'+
        '- G/G* 使用同一 demand 下 SW 已证明最优的 target GPU 数作为分母；本实验各变体均达到该 GPU 数。\n'+
        '- GPU-rounds 为纳入统计轮次的 target GPU 数之和，不假定每轮具有相同实际持续时间。\n'+
        '- Pair overlap = Σ min(current workload/profile count, target workload/profile count)；不含物理 GPU/slot 信息。\n'+
        '- CP 为依赖 DAG 的最长加权路径，假设依赖满足即开始、无限并行；不是动作时长总和。\n'+
        '- Deficit = 对 workload 求和的 ∫ max(0, 1 − C_i(t)/min(d_i^current,d_i^target)) dt；零 demand 项忽略。具体事件生效点及积分末端限制见安全性边界。\n'+
        '- Unguarded actions 按存在不安全合法拓扑前缀的减容动作去重计数；unsafe transitions 则按该计数 > 0 的计划计数，二者不混用。')
    (ROOT/'reports').mkdir(exist_ok=True)
    document = '\n\n'.join(parts)
    (ROOT/'reports/4.4-4.5-results.md').write_text(document+'\n',encoding='utf-8')

if __name__=='__main__':main()

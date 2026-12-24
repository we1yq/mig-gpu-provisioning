"""Read-only analysis and established-style panels for the multi-batch rerun."""
import argparse
import json
from pathlib import Path

import pandas as pd
import plot_sections_4_2_4_3 as quality_plot
from write_sections_4_2_4_3_results import table as scalar_table
import rerun_paths as rp

ROOT = Path(__file__).resolve().parent
OUT = rp.results("", "results/multibatch_rerun/20260924")
FIGURES = rp.figures("", "figures/multibatch_20260924")
REPORTS = rp.reports("", "reports/multibatch_20260924")


def table(frame):
    formatted = frame.map(lambda value: json.dumps(value, ensure_ascii=False)
                          if isinstance(value, (list, tuple, dict)) else value)
    return scalar_table(formatted)


def save_panel(fig, stem, plt):
    """Keep identical exported canvas dimensions instead of per-label tight crops."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        if ax.get_ylabel() == "Target planning time (s)":
            ax.set_ylabel("Target time (s)", labelpad=1)
    # Remove exterior whitespace, without changing the publication canvas size.
    for _ in range(6):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in fig.axes:
            bounds = ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
            pos = ax.get_position()
            padx = .01 / fig.get_figwidth()
            pady = .01 / fig.get_figheight()
            left = pos.x0 + padx - bounds.x0
            bottom = pos.y0 + pady - bounds.y0
            right = pos.x1 + 1 - padx - bounds.x1
            top = pos.y1 if fig.legends else pos.y1 + 1 - pady - bounds.y1
            ax.set_position([left, bottom, right-left, top-bottom])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        for label in [ax.xaxis.label, ax.yaxis.label]:
            if not label.get_text():
                continue
            bbox = label.get_window_extent(renderer)
            if bbox.x0 < 0 or bbox.y0 < 0 or bbox.x1 > fig.bbox.width or bbox.y1 > fig.bbox.height:
                raise ValueError(f"Clipped label in {stem}: {label.get_text()}")
    fig.savefig(FIGURES / (stem+".pdf"))
    fig.savefig(FIGURES / (stem+".png"), dpi=300)
    plt.close(fig)

PROTOCOL = """七个workload，84个实测可行option，vision batch=1/4/16/32/64，语言模型只有实测batch=1。以成功且有限正值测量的吞吐中位数和各次p95中位数构建catalog；严格按用户确认的SLO过滤，未使用延迟截断。完整输入与SHA256见 `eval/results/multibatch_rerun/20260924/catalog/`。

Gurobi 13.0.1，Threads=8，Seed=1，MIPGap=0；Stage 1/2无时限且只接受OPTIMAL。Stage 1关闭option dominance pruning，非空源保留L1；Stage 2非空源为W-only，空源沿用最小化workload-GPU关联数的cold-start collocation目标，两者均有slot排他与最终物理吞吐约束。Joint上限600秒；非OPTIMAL不能称为oracle。规划机器为Apple M1 / 16GB，与旧实验相同。时间实验串行运行。

四方法共享同一多batch可行输入，但内部选择规则不同：ParvaGPU候选保留batch维度；Jormungandr枚举前对同一workload/profile选择吞吐最高的可行batch；Affinity保留位置时也采用该workload/profile的最高可行吞吐batch，residual交给ParvaGPU。位置保留不代表batch不变。SliceWise不开启option dominance pruning。未为了对齐输出而强迫各算法使用同一batch。

这些是离线规划结果，不是新的集群执行。Batch原地更新是模型假设，不能从preservation推导无服务中断。Weighted CP/deficit是未校准模型诊断，不是实测迁移时间。旧结果保留，不混用旧catalog的结论。"""


def write(section, parts):
    REPORTS.mkdir(parents=True, exist_ok=True)
    audit_path = OUT / 'transition_audit/results.csv'
    if section == '4.3' and audit_path.exists():
        audit = pd.read_csv(audit_path, dtype={'section': str})
        failed = audit[(audit.section == '4.3') & ~audit.audit_passed.astype(bool)]
        parts = [*parts, '## 后置转换审计\n\n该节是target-level链式实验，不是在线执行。'
                 '最新独立Stage-3审计中的失败如下；这些是转换规划器的失败，不证明baseline目标理论不可达。',
                 table(failed) if len(failed) else '全部链式计划通过后置容量与到达检查。']
    path = REPORTS / f"{section}-results.md"
    path.write_text("\n\n".join([f"# {section} 多 batch 重跑", "## 共享协议", PROTOCOL, *parts]) + "\n")
    print(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("section", choices=["4.2", "4.3", "4.4", "4.5", "bridge", "4.6", "4.7", "span"])
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    quality_plot.FIGURE_ROOT = FIGURES
    quality_plot.save = save_panel
    section = args.section
    data = args.data or OUT / section
    if section == "4.2":
        d = pd.read_csv(data / "summary.csv")
        assert len(d) == 72
        cfg = json.loads((data / "run_config.json").read_text())
        assert cfg["catalog"]["version"] == "multibatch-slo-v1"
        plt = quality_plot.setup_matplotlib()
        for col, label, stem, percent in [("gpu_count", "Target GPUs", "gpu_count", False),
                ("preservation_rate", "Preservation", "preservation", True),
                ("total_fragment_slices", "Fragment slices", "fragments", False)]:
            quality_plot.plot_grouped_bars(d, column=col, ylabel=label, stem="section4_2_"+stem, percent=percent, plt=plt)
        cols = ["source_gpu_count", "gpu_count", "source_instances", "target_instances", "preserved_placements", "preservation_rate", "total_fragment_slices", "target_planning_sec"]
        aggregate = d.groupby(["transition", "method"])[cols].mean().reset_index()
        aggregate.to_csv(data / "report_means.csv", index=False)
        from industrial_transition_probe import industrial_scenarios
        scenarios, transitions = industrial_scenarios()
        setup = pd.DataFrame(transitions, columns=["case", "event", "source", "target"])
        setup["interpretation"] = ["低负载到峰值", "峰值后压缩", "vision重负载转LLM重负载", "LLM重负载转vision重负载", "Llama从0.05 rps近空闲状态升为热点，并非从零加入", "Llama回到0.05 rps近空闲状态，并非完全删除"]
        demands = pd.DataFrame.from_dict(scenarios, orient="index").rename_axis("state").reset_index()
        write(section, ["## 场景与比较\n\nT0–T5，沿用industrial_scenarios的原始需求向量，未为新结果调整需求。每例用新catalog冷启动构造一个SW source，四方法共享该source；每方法三次重复。Parva使用target-to-source remapping；Jorm使用现有similarity-guided mapping；Affinity为retain-first加Parva residual。", table(setup), "## 完整需求（requests/s）", table(demands), "Preservation分母为source placements，batch不在匹配键中。碎片为usable与unusable之和，非stack。表中时间为均值；重复时间明细见原始CSV。", "## 完整逐例均值", table(aggregate), "## 三次运行原始值", table(d), f"## 数据与图\n\n数据：`{data}`。各面板独立PDF/PNG，3.35×1.78英寸、单行legend，位于`{FIGURES}`。"])
    elif section == "4.3":
        if (data / "latest_path.txt").exists():
            data = Path((data / "latest_path.txt").read_text().strip())
        epochs = pd.read_csv(data / "epoch_allocations.csv")
        sim = pd.read_csv(data / "allocation_similarity.csv")
        seq = pd.read_csv(data / "sequence.csv")
        assert len(epochs) == 300
        sim["edits"] = sim.source_instances + sim.target_instances - 2*sim.preserved_placements_mapped
        summary = sim.groupby(["trace_seed", "method"]).edits.sum().reset_index()
        gpu = epochs.groupby(["trace_seed", "method"]).gpu_count.sum().rename("gpu_rounds_R1_R15").reset_index()
        summary = summary.merge(gpu)
        summary.to_csv(data / "report_totals.csv", index=False)
        plt = quality_plot.setup_matplotlib()
        quality_plot.plot_trajectory(data, plt)
        quality_plot.plot_edits(data, plt)
        trajectory = epochs.pivot(index=["trace_seed", "round"], columns="method", values="gpu_count")
        gap = trajectory.subtract(trajectory["ours"], axis=0).reset_index()
        gap["round"] += 1
        gap.to_csv(data / "gpu_gaps.csv", index=False)
        seq["round"] += 1
        terminal = epochs[epochs["round"] == 14].copy()
        terminal["round"] += 1
        write(section, ["## 设置\n\n五seed：71/113/197/257/331，每条15轮，各方法从空源开始并继承自己的target，不共享后续source。R1初始化计入累计edits与本报告GPU-rounds；空源preservation为未定义。轨迹图仅预定seed71，起点(0,0)表示分配前；灰色竖带为valley。累计edits箱线图展示五seed总量并叠加五个点，不是逐round分布。", "链式只按target推进，未以Stage3成功执行作为推进条件，不等于在线系统实测。没有重置source反事实，不能将GPU差距扩大直接归因为路径依赖。", "## 各seed累计值", table(summary), "## R15终态（含碎片）", table(terminal), "## 相对SW的逐轮GPU差", table(gap), "## 完整需求序列", table(seq), f"数据：`{data}`；独立图：`{FIGURES}`。"])
    elif section in {"4.4", "4.5"}:
        import report_sections_4_4_4_5 as plot
        d = pd.read_csv(data / "results.csv")
        plot.save = save_panel
        plt = plot.style.setup_matplotlib()
        if section == "4.4":
            plot.plot_joint(d, plt)
            scales = sorted(d.loc[d.group == 'scaling', 'case'].unique(), key=lambda value: int(value[1:]))
            description = "T0–T5各三次，" + "/".join(scales) + "各一次；共享source/demand，Joint联合选择配置、布局与placement。超时行保留status/gap，不纳入最优质量比较。规模标签沿用原需求缩放，实际GPU数见表，不能将标签当作实际GPU数。"
        else:
            plot.A = data
            d = plot.load_ablation()
            d.loc[d.source_instances == 0, "preservation_rate"] = float("nan")
            d.to_csv(data / "analysis_rows.csv", index=False)
            plot.METHODS = ["SW", "SW-delta", "SW-W"]
            plot.plot_ablation(d, plt)
            import numpy as np
            for col, label, stem in [("unguarded_action_count", "Unguarded actions", "unguarded"),
                                     ("modeled_capacity_deficit_sec", "Modeled deficit (s)", "deficit_diagnostic")]:
                fig, ax = plt.subplots(figsize=quality_plot.PANEL_SIZE)
                for idx, method in enumerate(["SW", "SW-C"]):
                    sub = d[d.method == method]
                    values = [sub[sub.group == group][col].mean() for group in ["controlled", "chained"]]
                    ax.bar(np.arange(2)+(idx-.5)*.3, values, width=.3, color=plot.COLORS[method],
                           label="SliceWise" if method == "SW" else method, edgecolor="black", linewidth=.24)
                ax.set_xticks([0, 1], ["Controlled", "Chained"])
                ax.set_ylabel(label, labelpad=1)
                quality_plot.clean_axis(ax)
                fig.subplots_adjust(left=.18, right=.99, bottom=.24, top=.8)
                ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.3), frameon=False)
                save_panel(fig, "section4_5_"+stem, plt)
            description = "SW-delta只移除Stage1 L1；SW-W使用固定seed17/29/43的随机线性目标，不是均匀随机可行解；SW-C仅为安全负对照，主图不包含它。受控共享源；链式各变体独立演化，R1–R15，初始化edits纳入，preservation排除空源。Bridge-only另报。"
        numeric = d.select_dtypes("number").columns.difference(["repeat", "random_seed", "trace_seed"])
        means = d.groupby(["group", "method"])[numeric].mean().reset_index()
        details = []
        if section == "4.4":
            controlled = d[d.group == "controlled"].groupby(["case", "method"]).agg(
                runtime_median=("target_solve_sec", "median"), runtime_min=("target_solve_sec", "min"), runtime_max=("target_solve_sec", "max"),
                gpu_count=("target_gpu_count", "median"), preservation=("preservation_rate", "median"),
                status=("solver_status", lambda x: ";".join(sorted(set(x.dropna().astype(str)))))).reset_index()
            details = ["## 受控逐例时间中位数与范围", table(controlled)]
            scaling_columns = ["case", "method", "source_gpu_count", "target_gpu_count",
                               "target_solve_sec", "solver_status", "preservation_rate",
                               "node_count", "num_vars", "num_constraints", "objective_passes"]
            details += ["## 规模逐点结果（每点一次）", table(d.loc[d.group == "scaling",
                       [column for column in scaling_columns if column in d]])]
            details += ["规模图横轴为标称规模（log2），纵轴为target wall time（log）。"
                        "Joint的600秒TimeLimit不包含Python建模与提取；不能仅凭wall time判断超时。"
                        "每点只有一次运行，不作幂律拟合或声称固定倍增规律。"]
            version_audit = REPORTS / "4.4-joint-version-audit.md"
            if version_audit.exists():
                details += [f"新旧Joint目标、输入与搜索节点的核查见[版本核查]({version_audit})。"]
        else:
            status = d.groupby(["group", "method"]).agg(samples=("method", "size"),
                valid_plans=("stage3_valid", "sum"), unguarded_actions=("unguarded_action_count", "sum")).reset_index()
            details = ["## 有效性与负对照", table(status),
                       "无效计划的动作/CP/deficit不进入执行指标均值，不能把缺失值当零；target的preservation/edits仍可统计。保持率为逐例比例的宏平均，排除空source；edits包括初始化。SW-W三个seed均列出，不将其当作独立工作负载样本。SW-C的valid只表示DAG有效且到达目标，不表示容量安全。"]
        write(section, ["## 设置", description, *details, "## 分组均值（跨规模时间均值不用于速度结论）", table(means), "## 全部记录（失败及超时不删除）", table(d), f"数据：`{data}`；独立图：`{FIGURES}`。"])
    elif section == "span":
        d = pd.read_csv(data / "results.csv")
        write(section, ["仅Stage1；使用本次4.5保存SW源的同源反事实，不混用SW-delta链式源。min/max用固定G的精确ABS约束。span=0时归一化量为NaN。R1不启用正式L1，单独解读。", table(d)])
    elif section == "bridge":
        import numpy as np
        d = pd.read_csv(data / "results.csv")
        unique = d[d.repeat == 0]
        valid = unique[unique.valid.fillna(False).astype(bool)]
        plt = quality_plot.setup_matplotlib()
        for metric, label in [("headroom", "Extra GPU headroom"), ("peak_gpu", "Peak physical GPUs"),
                              ("drained_placements", "Drained placements"), ("total_actions", "Transition actions")]:
            fig, ax = plt.subplots(figsize=quality_plot.PANEL_SIZE)
            for idx, method in enumerate(["SW", "Bridge-only"]):
                sub = valid[(valid.group == "controlled") & (valid.method == method)].set_index("case").reindex([f"T{i}" for i in range(6)])
                ax.bar(np.arange(6)+(idx-.5)*.34, sub[metric], width=.34, color=["#EF767A", "#8C6BB1"][idx],
                       label="SliceWise" if method == "SW" else method, edgecolor="black", linewidth=.24)
                for case_index, value in enumerate(sub[metric]):
                    if pd.isna(value):
                        ax.text(case_index+(idx-.5)*.34, .04, "invalid", rotation=90,
                                transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6)
            ax.set_xticks(range(6), [f"T{i}" for i in range(6)])
            ax.set_ylabel(label, labelpad=1)
            quality_plot.clean_axis(ax)
            fig.subplots_adjust(left=.18, right=.99, bottom=.24, top=.8)
            ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.3), frameon=False)
            quality_plot.save(fig, "stage3_strategy_"+metric, plt)
        config = json.loads((data / "run_config.json").read_text())
        failures = d[~d.valid.fillna(False).astype(bool)]
        write(section, ["固定本次4.5的SW source/target，仅对布局重配强制Bridge。保留三类依赖及相同设备复用规则。ASAP无限并行下峰值，不是最小所需设备数；headroom=max(0,peak-max(source,target))。无效计划不进入设备均值，图中标invalid而非0。",
                        f"受控阶段失败记录：{len(failures)}；是否按协议扩展链式：{config['chained_executed']}。失败是当前Stage3实现生成计划失败，不能据此声称目标本身不可达。不能把只在成功子集上的设备差异概括成两种策略都满足不变式的全场景比较。",
                        "## 失败记录", table(failures), "## 全部记录", table(d)])
    elif section == "4.7":
        import numpy as np
        import pickle
        import run_scalability_final
        d = pd.read_csv(data / "results.csv")
        plt = quality_plot.setup_matplotlib()
        parts = ["D1沿用旧balanced/shift需求形状，统一缩放source和target；D2等分需求复制workload，整数效应会改变实际GPU数；D3固定seed71嵌套抽取逻辑选项，物理catalog保持完整，实际每workload选项数不超过自身菜单。每点三次，图为median和min/max，不是置信区间。", table(d)]
        for (dim, scenario), sub in d.groupby(["dimension", "scenario"], sort=False):
            sub = sub[sub.valid.fillna(False).astype(bool)]
            if sub.empty:
                continue
            order = list(dict.fromkeys(sub.x.astype(str)))
            fig, ax = plt.subplots(figsize=quality_plot.PANEL_SIZE)
            for idx, col in enumerate(["stage1_sec", "stage2_sec", "stage3_sec"]):
                groups = [sub[sub.x.astype(str) == x][col].dropna() for x in order]
                mid = np.array([g.median() for g in groups])
                ax.errorbar(range(len(order)), mid, yerr=[mid-np.array([g.min() for g in groups]), np.array([g.max() for g in groups])-mid],
                            label=f"Stage {idx+1}", color=["#EF767A", "#8C6BB1", "#7C8791"][idx], linewidth=1.2, capsize=1.8)
            ax.set_xticks(range(len(order)), order)
            ax.set_xlabel({"D1": "Nominal target GPUs", "D2": "Workloads", "D3": "Logical option limit"}[dim], labelpad=1)
            ax.set_ylabel("Planning time (s)", labelpad=1)
            ax.set_yscale("log")
            quality_plot.clean_axis(ax)
            fig.subplots_adjust(left=.18, right=.99, bottom=.25, top=.8)
            ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.3), frameon=False)
            quality_plot.save(fig, "section4_7_"+dim+"_"+scenario, plt)
        if (data / "crossovers.json").exists():
            cross = pd.DataFrame(json.loads((data / "crossovers.json").read_text()))
            if not cross.empty:
                parts += ["## 枚举与Affinity对照", table(cross)]
        sources = []
        for path in sorted(data.glob("*_source.pkl")):
            source = pickle.loads(path.read_bytes())
            metrics = source.state.metadata["build_metrics"]
            sources.append(dict(point=path.stem.removesuffix("_source"), gpu_count=source.result.gpu_count,
                stage1_sec=source.stage1_sec, stage2_sec=source.stage2_sec,
                total_source_sec=source.stage1_sec+source.stage2_sec,
                stage2_objective=metrics.get("objective_mode"),
                stage2_status=metrics.get("solver_status"), stage2_nodes=metrics.get("node_count"),
                stage2_vars=metrics.get("num_vars"), stage2_constraints=metrics.get("num_constraints"),
                workload_gpu_incidence=metrics.get("cold_workload_gpu_incidence")))
        parts += ["## 冷启动source构造（不在主图target计时内）\n\n每点source只构造一次；具体目标模式见下表，cold_start_feasibility表示空源仅求可行物化，不优化集中度。这些耗时不能省略后声称规划器所有路径都是主图所示耗时。", table(pd.DataFrame(sources))]
        write(section, parts)
    elif section == "4.6":
        d = pd.read_csv(data / "epochs.csv")
        capacity = pd.read_csv(data / "workload_capacity.csv")
        placements = pd.read_csv(data / "placements.csv")
        coverage = pd.read_csv(data / "gpu_template_coverage.csv")
        plt = quality_plot.setup_matplotlib()
        fig, ax = plt.subplots(figsize=quality_plot.PANEL_SIZE)
        ax.plot(d["round"], d.measured_gpus / d.target_gpus, color="#EF767A", linewidth=1.3, label="Measured templates")
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Planning round", labelpad=1)
        ax.set_ylabel("Template coverage", labelpad=1)
        quality_plot.clean_axis(ax)
        fig.subplots_adjust(left=.18, right=.99, bottom=.25, top=.8)
        ax.legend(ncol=1, loc="upper center", bbox_to_anchor=(.5, 1.3), frameon=False)
        quality_plot.save(fig, "section4_6_template_coverage", plt)
        write(section, ["48轮原始需求不变，空源开始并继承新target；只重跑Stage1/2。按整卡profile/slot/workload/batch精确匹配旧实测template，包含idle MIG。不能用单实例catalog覆盖替代共置template实测，未覆盖容量记NaN。旧实机执行日志不改、不当作新planner执行证据。",
                        f"旧template验证表完全覆盖epoch：{int(d.fully_measured.sum())}/{len(d)}；GPU template覆盖：{int(coverage.covered.sum())}/{len(coverage)}；该旧验证表中的实例配置覆盖：{int(placements.option_covered.sum())}/{len(placements)}。这些数不是原始profiling覆盖率：新catalog所有option都有原始测量依据，但不能用构建catalog的测量替代独立共置template验证。catalog最小容量比：{capacity.catalog_ratio.min():.6f}，这不是独立实测容量比。覆盖图是诊断，不支持48轮实测容量保证。",
                        "## Epoch", table(d), "## 每workload覆盖", table(capacity)])
    else:
        filename = "epochs.csv" if section == "4.6" else "results.csv"
        d = pd.read_csv(data / filename)
        write(section, [f"本次数据路径：`{data}`。", "## 完整结果", table(d)])


if __name__ == "__main__":
    main()

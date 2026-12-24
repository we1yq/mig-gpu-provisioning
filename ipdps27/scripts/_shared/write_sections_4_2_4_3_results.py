"""Build the complete Markdown record from saved evaluation CSVs."""
from pathlib import Path
import json
import re
import pandas as pd

ROOT = Path(__file__).resolve().parent
E42 = ROOT / "results/industrial_transition_probe/20260922-042817"
E43 = ROOT / "results/progressive_churn_simulation/20260922-042840"
METHODS = ["ours", "affinity_first_parvagpu", "parvagpu_mig", "jormungandr"]
LABELS = dict(zip(METHODS, ["SliceWise", "Affinity-first", "Parva+Map", "Jormungandr"]))


def table(df):
    def cell(v):
        if pd.isna(v):
            return "-"
        if isinstance(v, float):
            return f"{v:.4f}".rstrip("0").rstrip(".")
        return str(v).replace("|", "\\|")
    return "\n".join([
        "| " + " | ".join(map(str, df.columns)) + " |",
        "| " + " | ".join(["---"] * len(df.columns)) + " |",
        *["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)],
    ])


def main():
    d = pd.read_csv(E42 / "summary.csv")
    epochs = pd.read_csv(E43 / "epoch_allocations.csv")
    seq = pd.read_csv(E43 / "sequence.csv")
    summary = pd.read_csv(E43 / "chained_summary_by_seed.csv")
    valleys = pd.read_csv(E43 / "valley_gpu_gap.csv")
    parts = ["# 4.2–4.3 完整实验结果\n\n更新：2026-09-22。数据来自已完成的固定协议重跑；本文档由保存的 CSV 生成。",
    """## 共享设置

- 规划机器：Apple M1 MacBook Air，4 performance + 4 efficiency cores，16 GB，macOS 15.7.3，原生 arm64。
- Gurobi 13.0.1；Threads=8、Seed=1、MIPGap=0；Stage 1/2 无时限，仅接受 OPTIMAL。
- Stage 1：min GPU → min logical L1 delta → max elastic slack → max remaining capacity；关闭 dominance option pruning。
- Stage 2：W-only exact workload preservation；使用合法 fragment-free physical layout catalog；保留 logical 3g → physical 4g 兼容规则。
- 字典序由 Gurobi hierarchical multi-objective 实现。不能将实现描述为手动逐层重建 MILP。
- Stage 3：capacity-safe effect-aware DAG。4.2 记录规划 preview 耗时和最终可达性；4.3 比较 target allocation，没有执行 Stage 3。
- 七类 workload 使用测试床测得的 throughput catalog 和 A100 MIG layout。延迟 SLO 的具体阈值尚未在本实验记录中核实，不能据此补写任意 SLO 数字。
- 四方法：SliceWise；Affinity-first + ParvaGPU residual；ParvaGPU + maximum-exact target-to-source GPU mapping；Jormungandr + configuration-similarity mapping（exact placement 解并列）。两种 mapping 均写回 target GPU ID。
- 颜色沿用红/黄/绿/蓝；每个图单独输出 PDF 和 PNG，固定 3.35 × 1.78 inch，每张自带单行 legend。折线无 marker，纵轴标签单行。LaTeX 负责拼版。

## 4.2 受控单步转换

每个场景从空集群构造资源最优 source，然后冻结给四方法。反向转换独立构造 source，T1 不继承 T0 target。冷启动没有既有 placement；相关保持目标对空 source 无既有状态偏好。四方法各重复三次，共 72 个 target。

Preservation = exact preserved source placements / source placements；exact key 包括 GPU、slice range、physical MIG profile、workload，不包括 batch。分母在同一 T 的四方法之间一致。

Fragment slices = usable free slots + unusable geometry holes。两者分开存储；物理 layout 无不可用 hole 不代表没有空闲 usable slot，也不代表资源分配最紧凑。

Planning runtime = target planning + Stage-3 preview，均为离线规划耗时，不是实际迁移时延。"""]
    scenario = d.drop_duplicates("transition")[["transition", "change", "source", "target", "source_gpu_count", "source_instances"]]
    parts += ["### 场景和共享 source\n\n" + table(scenario)]
    # Scenario construction is pure and does not invoke a solver.
    from industrial_transition_probe import industrial_scenarios
    demands, _ = industrial_scenarios()
    parts += ["### 完整需求设置\n\n沿用 catalog 中的需求/吞吐单位。T4/T5 的 hot arrival/departure 为需求升降；相关 Llama 在低需求端仍有 0.05，因此不是严格从零加入或彻底退役。\n\n" + table(pd.DataFrame.from_dict(demands, orient="index").rename_axis("Demand state").reset_index())]
    first = d.sort_values("repeat").drop_duplicates(["transition", "method"])
    first = first.copy()
    first["preservation_percent"] = first.preservation_rate * 100
    first["method"] = first.method.map(LABELS)
    parts += ["### 每个 T、每个方法的完整 target 指标\n\n三次重复的下列 target 指标相同，展示一次。\n\n" + table(first[["transition", "method", "gpu_count", "preserved_placements", "source_instances", "target_instances", "preservation_percent", "usable_fragment_slices", "unusable_fragment_slices", "total_fragment_slices"]])]
    runtime = d.groupby(["transition", "method"])[["target_planning_sec", "stage3_preview_sec", "total_planning_sec"]].agg(["median", "min", "max"])
    runtime.columns = [f"{a}_{b}" for a,b in runtime.columns]
    runtime = runtime.reset_index()
    runtime["method"] = runtime.method.map(LABELS)
    parts += ["### 规划耗时（秒）\n\n每项为三次重复的 median/min/max；分项中位数之和不一定等于总耗时中位数。\n\n" + table(runtime)]
    ratios = d.groupby("method").gpu_ratio_to_optimal.mean().reindex(METHODS)
    parts += ["### 4.2 结果分析\n\n" + table(pd.DataFrame({"Method": [LABELS[m] for m in METHODS], "Mean G/G*": ratios.values})),
    "Affinity-first 在 T0、T1、T4、T5 保持率最高（T1 与 Jorm 并列），但 GPU 更多。T2 SliceWise 最高，T3 Jorm 最高。因此数据支持资源与保持率之间存在取舍，不能声称 Affinity 总是保持最多。它是 retain-first 启发式，不是全局最大保持率求解器；mix shift 中的差异还不能单靠保持率证明实现最优或机制完整。\n\nParva 在 T1/T3/T5 与 SliceWise GPU 数相同，但保持率更低。Jorm 几乎无 fragment 却占用更多 GPU，表明空闲 slice 无法单独衡量 serving-option allocation efficiency。"]
    parts += ["## 4.3 链式运行\n\n五个 trace seed：71、113、197、257、331；Gurobi Seed 固定为 1。每条序列 A0–A14。A0 空 source 初始化后，四方法分别继承自己的 target。GPU-rounds 和 edits 均只计 A1–A14。\n\n每条序列起始一个 vision 和一个 language workload，随机加入四个类别，每次 hot 后紧跟 valley；hot 为该 workload nominal demand 的 3–8 倍，valley 将所有活跃 workload 设为 nominal 的 0.15–0.4 倍。add/hot 轮其余活跃 workload 回到 nominal。退休固定在 A13，最终 valley 固定在 A14；seed 改变退休对象、前面 add/hot 的合法顺序及倍数。\n\nPlacement edits = |source| + |target| − 2 × preserved，包含 source 删除和 target 新增。它是 allocation 对称差，不能等同于 workload migration 次数、Stage-3 action 数或并行 DAG 完成时间。\n\nGPU-rounds = Σ(A1–A14 target GPUs)。没有为各 round 指定真实时长，因此不是 GPU-hours。"]
    cols = ["gpu_rounds_a1_a14", "placement_edits_a1_a14", "terminal_gpu_count", "terminal_total_fragment_slices", "terminal_usable_fragment_slices", "terminal_unusable_fragment_slices", "terminal_largest_usable_fragment_slices"]
    aggregate = []
    for m in METHODS:
        row = {"Method": LABELS[m]}
        for c in cols:
            v = summary[summary.method == m][c]
            row[c] = f"{v.median():g} [{v.min():g}, {v.max():g}]"
        aggregate.append(row)
    parts += ["### 跨 seed 汇总：median [min, max]\n\n" + table(pd.DataFrame(aggregate))]
    named = summary.copy()
    named["method"] = named.method.map(LABELS)
    parts += ["### 全部 per-seed 结果\n\n" + table(named)]
    vg = []
    for m in METHODS[1:]:
        v = valleys[valleys.method == m]
        g = v.gpu_gap_vs_slicewise
        vg.append({"Method": LABELS[m], "Median gap": g.median(), "Min": g.min(), "Max": g.max(), "Positive valleys": f"{(g > 0).sum()}/{len(g)}", "Seeds with positive gap": v[g > 0].trace_seed.nunique()})
    parts += ["### Valley-round 对比\n\n" + table(pd.DataFrame(vg)),
    "### 4.3 结果分析与边界\n\nSliceWise 在五个 seed 上 GPU-rounds 都最少；跨 seed 中位 GPU-rounds 相比 Affinity、Parva、Jorm 分别减少 14.2%、19.0%、22.3%（这是中位数之比，不是逐 seed 相对下降的中位数）。Edits 在四个 seed 上最少；seed 197 中 Affinity 为 514、SliceWise 为 524，但 Affinity 为 136 GPU-rounds、SliceWise 为 119。\n\nAffinity 在 24/25 个 valley 多用 GPU，支持其 retain-first 策略在需求回落后常常未充分压缩。不能说完全不能收缩，也不能说差距单调累积。Jorm 在全部 valley 多用 GPU，但无空闲 fragment，额外 GPU 的原因不能全部归于碎片。\n\n该实验没有相同 demand 下重置 source 的反事实对照，因此差距由历史路径造成多少尚未分离。五条序列共享一个 churn skeleton，未验证其他结构的长期行为。图展示预定 seed 71；其他 seed 事件位置不同，不按 round 混合取中位轨迹。误差线是五 seed 的 min/max，不是置信区间。"]
    for seed in sorted(seq.trace_seed.unique()):
        parts += [f"### Seed {seed}：完整事件和需求\n\n" + table(seq[seq.trace_seed == seed])]
        trajectory = epochs[epochs.trace_seed == seed].pivot(index="round", columns="method", values="gpu_count").reindex(columns=METHODS).rename(columns=LABELS).reset_index()
        parts += [f"### Seed {seed}：逐轮 GPU count\n\n" + table(trajectory)]
    parts += ["## 验证与复现\n\n4.2：24 次 SliceWise 求解（含 6 个 source），4.3：75 次；Stage 1/2 全部 OPTIMAL。4.2 的 72 个 target 均通过 Stage-3 reachability preview。固定线程和 seed、三次相同 target 不等于跨平台运行时间完全确定。\n\n"]
    for root in [E42,E43]:
        parts += [f"数据目录：`{root.relative_to(ROOT.parent)}`。该目录的 `run_config.json` 记录 solver 状态和配置。git commit 只标识基础提交，工作区还有未提交脚本，不是完整代码快照。"]
    parts += ["绘图：`eval/plot_sections_4_2_4_3.py`；仅读取 CSV，无 solver。\n\n四张独立论文图："]
    for name in ["section4_2_gpu_count", "section4_2_preservation", "section4_3_gpu_trajectory_seed71", "section4_3_placement_edits"]:
        parts += [f"- [{name}.pdf](../figures/{name}.pdf)"]
    out = ROOT / "reports/4.2-4.3-results.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    document = "\n\n".join(parts).replace(
        "固定 3.35 × 1.78 inch",
        "使用 3.35 × 1.78 inch 画布并沿用旧脚本 tight 裁边、0.01 inch padding"
    )
    document = re.sub(r"\bA(\d+)\b", lambda match: f"A{int(match.group(1))}", document)
    placements = pd.read_csv(E43 / "allocation_similarity.csv")
    placements["edits"] = placements.source_instances + placements.target_instances - 2 * placements.preserved_placements_mapped
    total = placements.groupby(["trace_seed", "method"]).edits.sum().unstack("method").reindex(columns=METHODS)
    updated = []
    for method in METHODS:
        values = total[method]
        updated.append({"Method": LABELS[method], "Median": values.median(), "Min": values.min(), "Max": values.max()})
    note = "\n\n## 最新 edits 口径：包含初始化 R1\n\n当前论文箱线图统计 R1–R15 的累计 placement edits，包含空集群初始化成本。R1 的 edits 等于 target placements 数。GPU-rounds 暂仍按 R2–R15 统计。下文旧口径 edits 表格保留为排除初始化的补充分析，不能用来解释当前箱线图。\n\n" + table(pd.DataFrame(updated)) + "\n\n各 seed 的完整累计 edits：\n\n" + table(total.rename(columns=LABELS).reset_index())
    document = document.replace("## 共享设置", note + "\n\n## 共享设置", 1)
    document = document.replace("误差线是五 seed 的 min/max，不是置信区间。", "Edits 使用箱线图：箱体为五 seed 的第 25–75 百分位，中线为中位数，须为最小/最大值；叠加五个原始数据点。须不是置信区间。")
    document += "\n\n轮次展示统一使用 R1–R15；轨迹额外从 (0, 0) 空集群开始连线。当前 edits 箱线图包括 R1 初始化，GPU-rounds 保留 R2–R15 口径。原始 CSV 的 round=0–14、event 标签和 a1_a14 字段名保留以维持数据兼容；表内原始数值 round 加一即为展示编号。每个箱体包含五条序列的累计值。\n"
    document = re.sub(r"\bA(\d+)\b", lambda m: f"R{int(m.group(1))+1}", document)
    out.write_text(document + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()

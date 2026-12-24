"""Summarize trace-refresh ablation artifacts and draw separate compact figures."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from trace_refresh_common import OUT, REPORTS, FIGURES
from plot_progressive_churn_simulation import setup_matplotlib, save_fig
import rerun_paths as rp

DATA = OUT / "ablation"
REPORT = REPORTS / "4.5-ablation.md"
METHODS = ["SW", "SW-delta", "SW-W-17", "SW-W-29", "SW-W-43", "SW-C"]
COLORS = {"SW": "#EF767A", "SW-delta": "#A692BC", "SW-W-17": "#58636B",
          "SW-W-29": "#7C8791", "SW-W-43": "#A9AFB5", "SW-C": "#B67A91"}
LABEL = {"SW": "SW", "SW-delta": "SW-delta", "SW-W-17": "SW-W seed 17",
         "SW-W-29": "SW-W seed 29", "SW-W-43": "SW-W seed 43", "SW-C": "SW-C"}


def fmt(x, digits=3):
    return "—" if pd.isna(x) else f"{x:.{digits}f}"


def aggregate(d):
    rows = []
    for method in METHODS:
        s = d[d.variant == method]
        for metric in ["target_gpu_count", "preservation_rate", "placement_edits",
                       "unguarded_action_count", "modeled_capacity_deficit_sec"]:
            vals = pd.to_numeric(s.get(metric), errors="coerce") if not s.empty else pd.Series(dtype=float)
            row = next((r for r in rows if r["variant"] == method), None)
            if row is None:
                row = {"variant": method}
                rows.append(row)
            row[metric + "_mean"] = vals.mean()
            row[metric + "_n"] = int(vals.notna().sum())
    return pd.DataFrame(rows)


def make_figures(summary):
    plt = setup_matplotlib()
    d = pd.read_csv(DATA / "results.csv")
    main_methods = ["SW", "SW-delta", "SW-W-17", "SW-W-29", "SW-W-43"]
    tick_labels = {"SW": "SW", "SW-delta": "Δ", "SW-W-17": "W17",
                   "SW-W-29": "W29", "SW-W-43": "W43"}
    pooled = {}
    for method in main_methods:
        group = d[d.variant == method]
        denominator = pd.to_numeric(group.source_instances, errors="coerce").sum()
        numerator = pd.to_numeric(group.preserved_placements, errors="coerce").sum()
        pooled[method] = numerator / denominator if denominator else np.nan
    specs = [("target_gpu_count_mean", "Target GPUs", "target-gpus", False),
             ("pooled_preservation", "Preservation (%)", "preservation", True),
             ("placement_edits_mean", "Placement edits", "placement-edits", False)]
    (FIGURES / "ablation").mkdir(parents=True, exist_ok=True)
    for col, ylabel, stem, percent in specs:
        fig, ax = plt.subplots(figsize=(3.35, 1.78))
        x = np.arange(len(main_methods))
        vals = [pooled[m] * 100 if percent else summary.loc[summary.variant == m, col].iloc[0]
                for m in main_methods]
        ax.bar(x, vals, width=.64, color=[COLORS[m] for m in main_methods],
               edgecolor="#30343B", linewidth=.3)
        ax.set_xticks(x, [tick_labels[m] for m in main_methods])
        ax.set_ylabel(ylabel, labelpad=2)
        if percent:
            ax.set_ylim(0, 100)
        ax.grid(axis="y", color="#D9DEE8", linewidth=.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.subplots_adjust(left=.17, right=.98, bottom=.31, top=.96)
        _check_ylabel_bounds(fig, ax)
        save_fig(fig, FIGURES / "ablation" / stem, plt)

    swc = d[d.variant == "SW-C"]
    unsafe_cases = int((pd.to_numeric(swc.unguarded_action_count, errors="coerce").fillna(0) > 0).sum())
    fig, ax = plt.subplots(figsize=(3.35, 1.78))
    ax.bar([0], [unsafe_cases], width=.34, color=COLORS["SW-C"],
           edgecolor="#30343B", linewidth=.3)
    ax.text(0, unsafe_cases + .8, f"{unsafe_cases}/{len(swc)}", ha="center", va="bottom")
    ax.set_xticks([0], ["SW-C"])
    ax.set_xlim(-.7, .7)
    ax.set_ylabel("Unsafe-prefix cases", labelpad=2)
    ax.set_ylim(0, max(1, len(swc)) * 1.12)
    ax.grid(axis="y", color="#D9DEE8", linewidth=.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.subplots_adjust(left=.22, right=.98, bottom=.22, top=.96)
    _check_ylabel_bounds(fig, ax)
    save_fig(fig, FIGURES / "ablation" / "unguarded-actions", plt)


def _check_ylabel_bounds(fig, ax):
    fig.canvas.draw()
    box = ax.yaxis.label.get_window_extent(fig.canvas.get_renderer())
    width, height = fig.canvas.get_width_height()
    pad = 4
    if box.x0 < pad or box.y0 < pad or box.x1 > width - pad or box.y1 > height - pad:
        raise RuntimeError(f"Y-axis label is outside canvas: {box.bounds}, canvas={width}x{height}")


def main():
    d = pd.read_csv(DATA / "results.csv")
    if "variant" not in d:
        d["variant"] = d.method
    d["stage3_valid"] = d.dag_valid.fillna(False).astype(bool) & d.reached_target.fillna(False).astype(bool)
    d.to_csv(DATA / "analysis_rows.csv", index=False)
    summary = aggregate(d)
    summary.to_csv(DATA / "summary.csv", index=False)
    round_counts = d.groupby(["variant", "stage3_valid"], dropna=False).size().rename("cases").reset_index()
    round_counts = round_counts.rename(columns={"stage3_valid": "dag_reached"})
    round_counts.to_csv(DATA / "status_counts.csv", index=False)
    make_figures(summary)

    # Use the validated multibatch controlled cases, kept separate from this trace.
    old_path = rp.results("4.5", "results/final_offline_20260924/4.5") / "analysis_rows.csv"
    old = pd.read_csv(old_path)
    old = old[old.group == "controlled"].copy()
    old_summary = old.groupby("method").agg(cases=("transition", "count"),
        mean_gpu=("target_gpu_count", "mean"), mean_preservation=("preservation_rate", "mean"),
        mean_edits=("placement_edits", "mean")).reset_index()
    old_summary.to_csv(DATA / "controlled_existing_summary.csv", index=False)

    lines = ["# 4.5 Trace-refresh contract ablation", "",
        "## 協議", "",
        "輸入為 §4.3 冻结的 30-minute window-peak demand.csv：48 个窗口，R1 为初始化，R2–R48 为 47 次负载转移；视觉 workload 固定均值 220 req/s，语言 workload 固定均值 0.5 req/s。输入目标与来源 target 来自已保存的 §4.3 输出；SW 不重新求解。Agent A 的 `audit/30min/plans/R{n}_ours.pkl` 默认计划缓存优先，若缓存尚未生成则使用 §4.3 冻结 target。", "",
        "Stage 1/2 使用 Gurobi 13.0.1、Threads=8、Seed=1、MIPGap=0、无时限；只接受 OPTIMAL。所有 Stage 1/2 MILP 与 capacity-prefix audit 的 Gurobi LP 均持有共享 advisory lock。缓存检查发生在锁外，等待缓存时不持锁。没有修改 formal Stage 1–3 或核心算法。", "",
        "- SW-delta 仅关闭 Stage 1 current-aware logical L1 tie-break，其余约束及目标保持一致。",
        "- SW-W 使用固定随机线性 Stage 2 目标 seeds 17、29、43；每条链使用自己的上一轮状态作为来源，Stage 1 也以该状态计算常规连续性目标。三个 seed 是同一条 trace 上三个目标系数设置，不是三个独立 trace。",
        "- 图中简写 Δ=SW-delta，W17/W29/W43 分别对应 Stage 2 random-objective seeds 17/29/43。主图不画 SW-C；SW-C 仅在独立 capacity-prefix witness 图中呈现。",
        "- SW-C 使用完全相同的 SW source/target/action multiset，仅移除 capacity edges，作为负对照，不并入主变体汇总。",
        "- 各变体目标链互相独立；SW-W 并不在 R2 起共享 SW source。R1 共用空 source。",
        "- R1 初始化编辑计入 edits/GPU 统计；preservation 总量使用 preserved placements / source placements，排除空的 R1 source。另保留逐轮 preservation rate 的宏平均。",
        "- Stage 3 对全部计划执行前缀累计容量审计。DAG 到达目标与 capacity-safe 分开计数。CP 与 deficit 是未校准诊断值，不解释为实测执行时间或安全证明替代品。Target-level allocation metrics 与执行有效性分开报告。", "",
        "- `capacity-audit failure` 表示闭集 LP 找到至少一个合法拓扑前缀：在某个消费者动作完成后、其后继动作尚未完成时，可用 workload capacity 低于最终所需 capacity。计数按含至少一个此类消费者动作的 case 统计，是可能发生的危险前缀见证，不是观测到的真实执行违例或实际迁移轨迹。", "",
        "没有操作真实集群；未运行 §4.6 或 Joint。", "",
        "## 本次链式结果", "",
        "下表按变体汇总 R1–R48。SW-W 三行分别列出固定系数种子，绝不作为额外独立 trace。pooled preservation 为 sum(preserved placements)/sum(source placements)，排除空的 R1 source；宏平均另列。执行诊断的有效样本数可能因 Stage 3 无效而小于 48。", "",
        "| Variant | cases | GPU-rounds / GPU-hours | total edits | pooled preservation | preservation macro mean | DAG reached target | capacity-audit failures | deficit diagnostic mean (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in METHODS:
        s = d[d.variant == m]
        valid = s[s.stage3_valid]
        gpu = pd.to_numeric(s.target_gpu_count, errors="coerce").mean()
        pres = pd.to_numeric(s.preservation_rate, errors="coerce").mean()
        edits = pd.to_numeric(s.placement_edits, errors="coerce").mean()
        gpu_rounds = pd.to_numeric(s.target_gpu_count, errors="coerce").sum()
        total_edits = pd.to_numeric(s.placement_edits, errors="coerce").sum()
        preserved = pd.to_numeric(s.preserved_placements, errors="coerce").sum()
        source = pd.to_numeric(s.source_instances, errors="coerce").sum()
        pooled = preserved / source if source else float("nan")
        failures = int((pd.to_numeric(s.unguarded_action_count, errors="coerce").fillna(0) > 0).sum())
        deficit = pd.to_numeric(valid.get("modeled_capacity_deficit_sec"), errors="coerce").mean()
        lines.append(f"| {m} | {len(s)} | {int(gpu_rounds)} / {fmt(gpu_rounds * .5, 1)} | {int(total_edits)} | {int(preserved)}/{int(source)} = {fmt(pooled * 100, 2)}% | {fmt(pres)} | {int(s.stage3_valid.sum())}/{len(s)} | {failures} | {fmt(deficit)} |")
    sw = d[d.variant == "SW"]
    sw_gpu_rounds = int(pd.to_numeric(sw.target_gpu_count, errors="coerce").sum())
    sw_edits = int(pd.to_numeric(sw.placement_edits, errors="coerce").sum())
    sw_preserved = int(pd.to_numeric(sw.preserved_placements, errors="coerce").sum())
    sw_source = int(pd.to_numeric(sw.source_instances, errors="coerce").sum())
    sw_identity = {"gpu_rounds": sw_gpu_rounds, "gpu_hours": sw_gpu_rounds * .5,
        "edits": sw_edits, "preserved": sw_preserved, "source_instances": sw_source,
        "pooled_preservation_percent": 100 * sw_preserved / sw_source if sw_source else None,
        "expected_section4_3": {"gpu_rounds": 600, "gpu_hours": 300, "edits": 1620,
                                "preserved": 1468, "source_instances": 2262}}
    (DATA / "sw_identity_check.json").write_text(json.dumps(sw_identity, indent=2) + "\n")
    lines += ["", f"SW identity check against frozen §4.3: {sw_gpu_rounds} GPU-rounds ({fmt(sw_gpu_rounds * .5, 1)} GPU-hours), {sw_edits} edits, pooled preservation {sw_preserved}/{sw_source} = {fmt(100 * sw_preserved / sw_source if sw_source else float('nan'), 2)}%. Expected 600 / 300 / 1,620 / 1,468 of 2,262; any mismatch is explicitly visible here.", ""]
    lines += ["", "### Status and failure accounting", "",
        "| Variant | rows | DAG reached target | capacity audit failures | capacity-safe cases | did not reach target | planning exceptions saved as blocked |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for m in METHODS:
        s = d[d.variant == m]
        dagbad = int((~s.dag_valid.fillna(False).astype(bool)).sum())
        notreached = int((s.reached_target.fillna(False).astype(bool) == False).sum())
        blocked = int(s.stage3_error.fillna("").str.contains("blocked", case=False).sum()) if "stage3_error" in s else 0
        capbad = int((pd.to_numeric(s.unguarded_action_count, errors="coerce").fillna(0) > 0).sum())
        cap_safe = int(((pd.to_numeric(s.unguarded_action_count, errors="coerce").fillna(0) == 0) &
                        s.dag_valid.fillna(False).astype(bool) & s.reached_target.fillna(False).astype(bool)).sum())
        lines.append(f"| {m} | {len(s)} | {int(s.stage3_valid.sum())} | {capbad} | {cap_safe} | {notreached} | {blocked} |")
    solve_records = json.loads((DATA / "run_config.json").read_text()).get("solves", [])
    lines += ["", "### Stage 1/2 求解状态", "",
        "| Variant | targets | Stage 1 OPTIMAL | Stage 2 OPTIMAL | nonoptimal / failed records |",
        "|---|---:|---:|---:|---:|"]
    for m in METHODS[:-1]:
        records = [r for r in solve_records if r.get("variant") == m]
        s1 = sum(r.get("stage1_status") == "OPTIMAL" and r.get("stage1_optimality_proven") is True for r in records)
        s2 = sum(r.get("stage2_status") == "OPTIMAL" and r.get("stage2_optimality_proven") is True for r in records)
        lines.append(f"| {m} | {len(records)} | {s1} | {s2} | {len(records) - min(s1, s2)} |")
    lines += ["", "SW 为 §4.3 冻结解，状态来自其保存的 Stage 1/2 metadata；其它四个变体为本轮求解记录。SW-C 不运行 Stage 1/2。", "",
        "SW-C 的 capacity edge removal 属于有意负对照。48/48 均形成有效 DAG 并到达 target，但 38/48 capacity audit failures，因此仅 10/48 为 capacity-safe；SW-C 不应被解读为 48 个可安全执行的迁移。未校准 CP/deficit 仅描述模型诊断。", "",
        "## 既有受控对照（单独来源）", "",
        f"受控对照直接取自已验证完成的 multibatch final offline rerun：`{old_path.relative_to(Path(__file__).resolve().parent)}`，对应版本为 `final_offline_20260924/4.5`；阶段状态见 `reports/final_offline_20260924/status.md`，结果说明见 `reports/final_offline_20260924/4.5-results.md`。未重跑，且与本次链式 trace 分开。", "",
        "| Existing variant | cases | mean target GPU | mean preservation | mean placement edits |",
        "|---|---:|---:|---:|---:|"]
    for _, r in old_summary.iterrows():
        lines.append(f"| {r.method} | {int(r.cases)} | {fmt(r.mean_gpu)} | {fmt(r.mean_preservation)} | {fmt(r.mean_edits)} |")
    lines += ["", "受控多 batch 数据有 6 个 controlled case；SW-W 的 3 个目标系数 seeds 按 18 条记录汇总，仍然是同一组受控负载，不作为独立负载数。旧的单 batch `results/section4_5_final/20260922-revised-v2` 已被该 multibatch rerun supersede，本报告不引用其数值。此受控表与新 trace 不合并推断。", "",
        "## 文件", "",
        f"数据与计划：`{DATA}`。独立图：`{FIGURES / 'ablation'}`，每项分别输出 PDF 和 PNG；无拼接 PDF。", "",
        "协议完整性通过状态由 `status.json` 记录。任何求解或审计失败均保留在原始结果及计划目录，并由状态计数显式列出。", ""]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()

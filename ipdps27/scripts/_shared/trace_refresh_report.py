"""Render saved trace-refresh factorial rows and standalone paper panels."""
from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plot_sections_4_2_4_3 as style
from write_sections_4_2_4_3_results import table
from trace_refresh_common import OUT, REPORTS, FIGURES as TRACE_FIGURES

ROOT = Path(__file__).resolve().parent
DATA = OUT / "factorial"
FIGURES = TRACE_FIGURES / "factorial"
METHODS = ["SW", "SW-Reuse", "Bridge-only", "Bridge-only-Reuse"]
COLORS = {"SW": "#EF767A", "SW-Reuse": "#8C6BB1",
          "Bridge-only": "#7C8791", "Bridge-only-Reuse": "#B07D62"}
LABELS = {"SW": "SW", "SW-Reuse": "SW−Reuse",
          "Bridge-only": "Bridge", "Bridge-only-Reuse": "Bridge−Reuse"}


def render_factorial_plots(ok, plt):
    FIGURES.mkdir(parents=True, exist_ok=True)
    style.FIGURE_ROOT = FIGURES
    specs = [("headroom", "Peak headroom (GPU)"),
             ("acquisitions", "GPU acquisitions"),
             ("drain_count", "Drain events"),
             ("abstract_actions", "Abstract actions"),
             ("cp_seconds_uncalibrated", "CP (s, uncalibrated)")]
    for metric, ylabel in specs:
        fig, ax = plt.subplots(figsize=(3.35, 1.65))
        samples = [ok.loc[ok.method == method, metric].dropna().to_numpy() for method in METHODS]
        means = np.array([values.mean() if len(values) else np.nan for values in samples])
        minima = np.array([values.min() if len(values) else np.nan for values in samples])
        maxima = np.array([values.max() if len(values) else np.nan for values in samples])
        ax.bar(np.arange(4), means, width=.58, color=[COLORS[m] for m in METHODS],
               edgecolor="black", linewidth=.35, zorder=2)
        ax.errorbar(np.arange(4), means,
                    yerr=np.vstack((means - minima, maxima - means)), fmt="none",
                    ecolor="black", elinewidth=.8, capsize=2.5, capthick=.8, zorder=3)
        for i, (mean, high) in enumerate(zip(means, maxima)):
            if np.isfinite(high):
                align = "left" if i == 0 else "right" if i == len(METHODS) - 1 else "center"
                ax.annotate(f"max {high:g}", (i, high), xytext=(0, 3),
                            textcoords="offset points", ha=align, va="bottom", fontsize=5.5)
        ax.set_xticks(np.arange(4), [LABELS[m] for m in METHODS], fontsize=5.5)
        ax.set_ylabel(ylabel, labelpad=1)
        ax.grid(axis="y", color="#D9DEE8", linewidth=.5)
        ax.set_axisbelow(True)
        ymax = np.nanmax(maxima) if np.isfinite(maxima).any() else 1
        ymin = np.nanmin(minima) if np.isfinite(minima).any() else 0
        span = max(ymax - min(0, ymin), 1)
        ax.set_ylim(min(0, ymin), ymax + .15 * span)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        fig.subplots_adjust(left=.18, right=.97, bottom=.25, top=.96)
        stem = FIGURES / f"trace_refresh_factorial_{metric}"
        fig.savefig(stem.with_suffix(".pdf"), dpi=300)
        fig.savefig(stem.with_suffix(".png"), dpi=300)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plots-only", action="store_true",
                        help="Read the saved factorial CSV and update figures only")
    args = parser.parse_args()
    d = pd.read_csv(DATA / "results.csv")
    metrics = ["peak_physical_gpu", "headroom", "acquisitions", "reuses", "distinct_physical_devices",
               "drain_count", "drained_placement_count", "primitive_actions", "abstract_actions",
               "partial_choices", "inplace_choices", "bridge_choices", "cp_seconds_uncalibrated",
               "capacity_guard_violations", "cumulative_capacity_guard_violations"]
    d[metrics] = d[metrics].apply(pd.to_numeric, errors="coerce")
    ok = d[d.valid.astype(str).str.lower().eq("true")]
    plt = style.setup_matplotlib()
    render_factorial_plots(ok, plt)
    if args.plots_only:
        return

    REPORTS.mkdir(parents=True, exist_ok=True)
    d.to_csv(DATA / "results.csv", index=False)
    means = ok.groupby("method")[metrics].mean().reindex(METHODS).reset_index()
    means.to_csv(DATA / "means.csv", index=False)
    method_summary = ok.groupby("method")[metrics].agg(["mean", "median", "min", "max"]).reindex(METHODS)
    failures = d[~d.valid.astype(str).str.lower().eq("true")]
    text = ["# 新轨迹 Stage3：2×2 factorial",
        "## 协议",
        "固定使用 2026-09-25 新链 30min SW48round 的保存 source/target（R1–R48），不重跑 Stage1/2。四组为 SW（greedy+reuse）、SW-Reuse（greedy、no reuse）、Bridge-only（bridge、reuse）、Bridge-only-Reuse（bridge、no reuse）。SW 原始 plan dict 直接读取 `audit/30min/plans/Rn_ours.pkl`；其他三组仅生成 Stage3 计划。SW cache 缺失逐项记录为失败，不另行重建默认 SW。目标级统计，不执行集群操作。",
        "动作时长使用相同 ASAP schedule 与 empirical action weights；CP 是未校准模型诊断，不作运行速度结论。并行的非 MILP 工作可能争用 CPU，墙钟时间不作为比较指标。",
        "## 有效样本的逐 case 等权汇总", table(means),
        "## 验证和失败",
        f"总记录 {len(d)}，有效 {len(ok)}，失败/不可用 {len(failures)}。Reuse 对照逐 pair 验证 executed action 与容量 signature 相同；no-reuse 组另验证 acquisition 中物理设备 ID 不重复。",
        table(failures[[c for c in ["case", "method", "reached_target", "error"] if c in failures]]),
        "## 全部 case 明细", table(d),
        "headroom = max(0, 生命周期峰值同时占用物理 GPU 数 − max(source GPU,target GPU))。这是资源生命周期峰值，不是历史上曾分配过的不同物理 ID 数；后者单列 distinct_physical_devices。Drain events 与 drained placements 分开计数。primitive actions 是实际 action dict 数；abstract actions 按既有 paper action counter 统计。capacity_guard_violations 是本次转换独立审计发现的违规动作数；cumulative_capacity_guard_violations 是按 R1 到 Rn 累加。独立审计逐 DAG 检查所有合法拓扑前缀。碎片的目标方案或 3g+3g 模板不用于推断无升级反事实。",
        f"旧 controlled 六场景结果位于 `eval/results/final_offline_20260924/stage3_factorial`，没有重跑，也没有并入本报告。数据 CSV：`{DATA}`。"]
    (REPORTS / "4.5-stage3-factorial.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

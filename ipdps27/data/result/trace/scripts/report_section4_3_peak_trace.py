"""Read-only reporting and separate publication panels for the peak trace."""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import progressive_churn_simulation as c
import plot_sections_4_2_4_3 as style
import report_multibatch_sections as report
from build_section4_3_peak_trace import OUT, ROOT, SOURCE
from build_mixed_public_trace import sha
from industrial_transition_probe import FULL_LAYOUT_SLOTS
import half_column
import rerun_paths as rp

FIGURES = rp.figures("trace", "figures/section4_3_peak_trace_20260925")
REPORTS = rp.reports("trace", "reports/section4_3_peak_trace_20260925")


def validate_and_plot_inputs():
    plt = style.setup_matplotlib()
    meta = json.loads((OUT / "30min/provenance.json").read_text())
    minute = pd.read_csv(OUT / "minute_scaled_rates.csv")
    counts = pd.read_csv(OUT / "minute_counts.csv")
    names = list(c.pq.WORKLOADS)
    assert len(counts) == len(minute) == 1440
    for w in names:
        assert np.isclose(minute[w].mean(), meta["mean_demand"][w])
        assert np.allclose(minute[w], counts[w]/60*meta["scale_factors"][w])
    peaks = {}
    colors = ["#2F6BFF", "#E4572E", "#17A398", "#8E44AD", "#D99A00", "#D45396", "#456990"]
    styles = ["-", "--", "-.", ":", "-", "--", "-."]
    labels = ["ResNet50", "VGG16", "ViT-base", "GPT-2 p64/o64", "GPT-2 p512/o512",
              "Llama p1024/o128", "Llama p2048/o64"]
    folder = FIGURES / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    for minutes in (30, 60):
        d = pd.read_csv(OUT / f"{minutes}min/demand.csv")
        peaks[minutes] = d[names]
        assert np.allclose(d[names], minute[names].groupby(np.arange(1440)//minutes).max())
        fig, ax = plt.subplots(figsize=(6.7, 4.3))
        for w, color, line, label in zip(names, colors, styles, labels):
            ax.step(np.r_[d.hour, 24], np.r_[d[w], d[w].iloc[-1]]/meta["mean_demand"][w],
                    where="post", color=color, linestyle=line, linewidth=1.15, label=label)
        ax.set_xlim(0, 24)
        ax.set_ylim(0, 90)
        ax.set_xticks([0, 6, 12, 18, 24])
        ax.set_xlabel("Relative hour", fontsize=12)
        ax.set_ylabel("Normalized request rate", fontsize=12)
        ax.tick_params(labelsize=11)
        style.clean_axis(ax)
        legend = fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=4,
                            fontsize=9, frameon=False, bbox_to_anchor=(.53, 1), columnspacing=.9)
        fig.canvas.draw()
        lower = legend.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted()).y0
        fig.tight_layout(pad=.35, rect=(0, 0, 1, lower-.008))
        p = ax.get_position()
        ax.set_position([p.x0, p.y0, p.width, lower-(2/72)/fig.get_figheight()-p.y0])
        fig.savefig(folder / f"{minutes}min_normalized_peak.pdf")
        fig.savefig(folder / f"{minutes}min_normalized_peak.png", dpi=220)
        plt.close(fig)
    assert np.allclose(peaks[60], peaks[30].groupby(np.arange(48)//2).max())
    (REPORTS / "input_validation.json").write_text(json.dumps(dict(passed=True,
        base_minutes=1440, base_means=meta["mean_demand"], peak30_rounds=48, peak60_rounds=24,
        hourly_equals_pairwise_max=True, shared_scaled_minute_stream=True), indent=2)+"\n")


def audit_targets(run):
    catalog = pd.read_csv(run / "feasible_options.csv")
    mu = {(r.workload, r.profile, int(r.batch)): float(r.mu) for r in catalog.itertuples()}
    checks = []
    previous = None
    for path in sorted((run / "targets").glob("R*.pkl"), key=lambda p: int(p.stem[1:])):
        payload = pickle.loads(path.read_bytes())
        if previous is not None:
            assert payload["sources"] == previous, "Broken per-method target-to-source chain"
        for method, target in payload["targets"].items():
            capacity, gpu_ids = {}, set()
            bounds, overlap, physical_mu, legal = True, False, True, True
            for gpu in target.gpus:
                assert gpu.gpu_id not in gpu_ids
                gpu_ids.add(gpu.gpu_id)
                ranges = []
                for inst in gpu.instances:
                    bounds &= 0 <= inst.start < inst.end <= 7
                    overlap |= any(max(inst.start, a) < min(inst.end, b) for a, b in ranges)
                    ranges.append((inst.start, inst.end))
                    expected = mu.get((inst.workload, inst.profile, int(inst.batch)))
                    physical_mu &= expected is not None and abs(expected-float(inst.mu)) < 1e-6
                    capacity[inst.workload] = capacity.get(inst.workload, 0)+float(inst.mu)
                occupied = {(int(i.start), int(i.end), str(i.profile)) for i in gpu.instances}
                legal &= any(occupied.issubset(set(layout)) for layout in FULL_LAYOUT_SLOTS)
            ok = all(capacity.get(w, 0)+1e-7 >= rate for w, rate in payload["target_demand"].items())
            checks.append(dict(round=path.stem, method=method, capacity_ok=ok,
                               physical_mu_ok=physical_mu, bounds_ok=bounds, overlap=overlap,
                               legal_layout=legal))
        previous = payload["targets"]
    df = pd.DataFrame(checks)
    assert df.capacity_ok.all() and df.physical_mu_ok.all() and df.bounds_ok.all()
    assert not df.overlap.any() and df.legal_layout.all()
    return df


def plot_panels(frame, minutes, ymax):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter
    from PIL import Image
    plt = style.setup_matplotlib()
    n = 1440//minutes
    for small in (False, True):
        folder = (half_column.folder(f"section4_3_peak_trace/{minutes}min/half_column") if small
                  else FIGURES / f"{minutes}min" / "single_column")
        folder.mkdir(parents=True, exist_ok=True)
        size = (half_column.WIDTH, half_column.HEIGHT) if small else style.PANEL_SIZE
        plt.rcParams.update({"font.size": 6.5 if small else 7, "axes.labelsize": 6.5 if small else 7,
                             "xtick.labelsize": 6.5 if small else 7, "ytick.labelsize": 6.5 if small else 7})
        panels = []
        for metric, label in [("gpu_count", "Target GPUs"), ("cumulative_edits", "Cumulative edits"),
                              ("preservation", "Preservation"), ("total_fragment_slices", "Fragment slices")]:
            fig, ax = plt.subplots(figsize=size)
            for method in reversed(style.METHODS):
                sub = frame[frame.method == method].sort_values("round")
                if metric == "preservation":
                    sub = sub[sub.source_instances > 0]
                x, y = (sub["round"]+1).to_numpy(), sub[metric].to_numpy()
                if metric == "gpu_count":
                    x, y = np.r_[0, x], np.r_[0, y]
                ax.plot(x, y, color=style.COLORS[method], linestyle=style.LINESTYLES[method],
                        linewidth=1 if small else 1.3, zorder=style.ZORDER[method])
            ticks = [1, n//4, n//2, 3*n//4, n]
            if small:
                ticks = [1, n//2, n]
            ax.set_xticks(ticks, [f"R{v}" for v in ticks])
            if small:
                ax.grid(axis="x", which="major", color="#E7E9ED", linewidth=.25)
            else:
                ax.set_xticks([v for v in range(1, n+1) if v not in ticks], minor=True)
                ax.grid(axis="x", which="both", color="#E7E9ED", linewidth=.25)
                ax.tick_params(axis="x", which="minor", length=1, width=.3)
            ax.set_xlim(0, n+.35)
            ax.set_xlabel("Planning round", labelpad=1)
            ax.set_ylabel(label, labelpad=1)
            ax.set_ylim(0, ymax[metric] if metric == "preservation" else ymax[metric]*1.06)
            if metric == "preservation":
                ax.set_yticks([0, .5, 1])
                if small:  # paper panels: percent in the axis label, plain numbers on the ticks
                    ax.set_ylabel("Preservation (%)", labelpad=1)
                    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f}"))
                else:
                    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            else:
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            style.clean_axis(ax)
            ax.tick_params(length=2, width=.5, pad=1)
            if not small:
                style.finish_panel(fig, lines=True)
            else:
                fig.subplots_adjust(left=.29, right=.985, bottom=.20, top=.985)
            panels.append((fig, metric))
        # Fit all independent panels together to preserve identical plot rectangles.
        for _ in range(6):
            proposed = []
            for fig, _ in panels:
                fig.canvas.draw()
                ax = fig.axes[0]
                b = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
                p = ax.get_position()
                top = p.y1 if not small else p.y1+1-.01/size[1]-b.y1
                proposed.append((p.x0+.01/size[0]-b.x0, p.y0+.01/size[1]-b.y0,
                                 p.x1+1-.01/size[0]-b.x1, top))
            left, bottom = max(p[0] for p in proposed), max(p[1] for p in proposed)
            right, top = min(p[2] for p in proposed), min(p[3] for p in proposed)
            for fig, _ in panels:
                fig.axes[0].set_position([left, bottom, right-left, top-bottom])
        for fig, stem in panels:
            if stem == "gpu_count":
                for _ in range(3):
                    fig.canvas.draw()
                    ax = fig.axes[0]
                    b = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
                    p = ax.get_position()
                    left = p.x0 + .01/size[0] - b.x0
                    ax.set_position([left, p.y0, p.x1-left, p.height])
            fig.canvas.draw()
            box = fig.axes[0].get_tightbbox(fig.canvas.get_renderer())
            assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.width and box.y1 <= fig.bbox.height
            fig.savefig(folder / f"{stem}.pdf")
            fig.savefig(folder / f"{stem}.png", dpi=300)
            plt.close(fig)
        if small:
            handles = [Line2D([0], [0], color=style.COLORS[m], linestyle=style.LINESTYLES[m], linewidth=1.2)
                       for m in style.METHODS]
            half_column.legend(handles, [style.LABELS[m] for m in style.METHODS], folder / "legend",
                               handlelength=1.3, columnspacing=.65, handletextpad=.3)
            preview = Image.new("RGB", (1005, 396), "white")
            for stem, xy in [("legend", (0, 0)), ("gpu_count", (0, 66)), ("cumulative_edits", (510, 66))]:
                with Image.open(folder / f"{stem}.png") as im:
                    preview.paste(im.convert("RGB"), xy)
            preview.save(folder / "preview.png")


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    validate_and_plot_inputs()
    meta = json.loads((OUT / "30min/provenance.json").read_text())
    summaries, frames, configurations = [], {}, {}
    for minutes in (30, 60):
        run = OUT / f"{minutes}min/run"
        if not (run / "run_config.json").exists():
            continue
        cfg = json.loads((run / "run_config.json").read_text())
        if not cfg.get("complete"):
            continue
        configurations[minutes] = cfg
        assert all(sha(ROOT / p) == digest for p, digest in cfg["code_sha256"].items()), "Code changed after solve"
        if len(configurations) == 2:
            assert configurations[30]["code_sha256"] == configurations[60]["code_sha256"]
        audit = audit_targets(run)
        audit.to_csv(REPORTS / f"{minutes}min_target_audit.csv", index=False)
        epochs = pd.read_csv(run / "epoch_allocations.csv")
        sim = pd.read_csv(run / "allocation_similarity.csv")
        assert sim.preserved_placements_raw.eq(sim.preserved_placements_mapped).all(), "Reported preservation must match saved physical targets"
        frame = epochs.merge(sim, on=["method", "round"], suffixes=("", "_similarity"), validate="one_to_one")
        frame = frame.sort_values(["method", "round"])
        assert len(frame) == 4*1440//minutes
        frame["edits"] = frame.source_instances+frame.target_instances-2*frame.preserved_placements_mapped
        assert (frame.edits >= 0).all()
        frame["cumulative_edits"] = frame.groupby("method").edits.cumsum()
        frame["preservation"] = frame.preserved_placements_mapped / frame.source_instances.replace(0, np.nan)
        frame["paper_round"] = frame["round"]+1
        frame["hour"] = frame["round"]*minutes/60
        frame.to_csv(REPORTS / f"{minutes}min_per_round.csv", index=False)
        frames[minutes] = frame
        for method in style.METHODS:
            sub = frame[frame.method == method]
            warm = sub[sub["round"] > 0]
            summaries.append(dict(interval_minutes=minutes, method=method, rounds=len(sub),
                mean_gpus=sub.gpu_count.mean(), peak_gpus=sub.gpu_count.max(), gpu_rounds=sub.gpu_count.sum(),
                gpu_hours=sub.gpu_count.sum()*minutes/60, total_edits=sub.edits.sum(),
                initialization_edits=sub.iloc[0].edits, warm_edits=warm.edits.sum(),
                preserved=warm.preserved_placements_mapped.sum(), source=warm.source_instances.sum(),
                pooled_preservation_pct=100*warm.preserved_placements_mapped.sum()/warm.source_instances.sum(),
                mean_fragments=sub.total_fragment_slices.mean(), final_gpus=sub.iloc[-1].gpu_count,
                final_fragments=sub.iloc[-1].total_fragment_slices))
        pd.DataFrame(cfg["solves"]).to_csv(REPORTS / f"{minutes}min_solver_records.csv", index=False)
        assert all(s["stage1_optimality_proven"] and s["stage2_optimality_proven"] for s in cfg["solves"])
    assert frames, "No complete interval yet"
    summary = pd.DataFrame(summaries)
    summary.to_csv(REPORTS / "summary.csv", index=False)
    ymax = {col: max(f[col].max() for f in frames.values()) for col in
            ("gpu_count", "cumulative_edits", "total_fragment_slices")}
    ymax["preservation"] = 1
    for minutes, frame in frames.items():
        plot_panels(frame, minutes, ymax)
    refs = pd.read_csv(OUT / "reference_throughputs.csv")
    minute = pd.read_csv(OUT / "minute_scaled_rates.csv")
    statistics = []
    for w in c.pq.WORKLOADS:
        row = dict(workload=w, raw_requests=int(pd.read_csv(OUT / "minute_counts.csv")[w].sum()),
                   scale_factor=meta["scale_factors"][w], mean_rps=minute[w].mean(), peak_minute_rps=minute[w].max())
        for minutes in (30, 60):
            row[f"mean_{minutes}min_peak_demand"] = pd.read_csv(OUT / f"{minutes}min/demand.csv")[w].mean()
        statistics.append(row)
    stats = pd.DataFrame(statistics)
    stats.to_csv(REPORTS / "demand_statistics.csv", index=False)
    parts = ["# 4.3 Chained Operation: 24h trace-derived window peaks",
        "## 状态与范围", f"完成频率：{list(frames)} 分钟。每个频率四方法；单一24小时trace组合，不再是旧五seed合成序列。"
        "本报告只描述离线target-level实验，不修改论文正文，不声称已在集群执行。旧实验与暂停的缩放试验均不覆盖。",
        "## 1. 数据来源与映射",
        "视觉侧使用 Huawei FaaS 2025 Region 5 day 30（200个CSV分片），以time_frontend为到达时间。"
        "排除5180条缺少该时间戳的记录。function key为funcName/userID/poolName。"
        "ResNet50、VGG16沿用请求总量前两名；ViT使用已确认的适度波动function。只有ViT是条件随机抽取，不应将三者都写成随机抽取。",
        "映射：`"+json.dumps(meta["huawei"]["mapping"])+"`。ViT候选条件：半小时计数CV在[0.1,1]、"
        "至少90%窗口非零、峰均比不超过3，排除另外两个function；7个候选按key排序，NumPy PCG64 seed71抽取。"
        "这是预览阶段确定的选择，未按此次方法结果筛选。",
        "语言侧使用BurstGPT v2.0的BurstGPT_without_fails_1.csv。排除首尾边界日后取时间排序中间日day30。"
        "按顺序分组：(p<=256,o<=128,total<=384)；否则(p<=1024,o<=512,total<=1536)；"
        "否则(p<=2048,o<=256)；其余。依次映射四个语言workload。"
        "只借用到达模式，不重放原始模型和逐请求token长度，不把它称为GPT-2/Llama的原始生产trace。",
        "两份数据按相对日内时间对齐，不是同一生产集群或同一绝对日期/时区的联合观测。"
        "来源：[Huawei](https://github.com/sir-lab/data-release/blob/main/README_data_release_2025.md)，"
        "[BurstGPT](https://github.com/HPMLL/BurstGPT)。下载地址及原始文件SHA256在provenance.json。",
        "## 2. 两个平均需求如何确定", report.table(refs),
        "每个workload取最小SLO可行profile上、跨batch的最大实测吞吐。四个语言workload中，"
        "Llama p2048/o64的1g/2g不通过筛选，因此用3g，不应简写成所有模型都只有1g/2g。"
        "Vision组三者算术平均219.931229 req/s，LLM组四者平均0.530492 req/s；"
        "按用户确认分别取整为220和0.5 req/s。两组内每个workload使用该均值。"
        "这是一种可复现的负载定标，不保证两组资源需求相同，也没有16 GPU约束。",
        "## 3. 窗口内峰值的精确定义",
        "原始日志按不重叠一分钟窗口计数（左闭右开，全天1440个窗口），r_i(m)=N_i(m)/60。"
        "alpha_i=D_group/mean_m(r_i(m))；scaled_i(m)=alpha_i*r_i(m)。"
        "30分钟需求d_i,k=max(scaled_i(m),m属于该30分钟窗口)，48轮；"
        "60分钟需求同理，24轮，严格等于相邻两个30分钟需求的最大值，而非平均值。"
        "两种设置底层请求流完全相同、全天请求总量相同；峰值需求的时间积分不是请求总量，且两种频率可以不同。"
        "无请求分钟记零，不混入公共曲线、不加jitter、不截峰、不设floor。",
        report.table(stats),
        "注意：220/0.5是底层请求流均值，不是窗口峰值需求均值。"
        "原预览图是半小时平均请求率除以全天均值，不能当成本实验峰值输入图。"
        "新inputs/*normalized_peak.pdf展示实际规划窗口峰值除以底层请求流全天均值，因而不应再读成均值为1的曲线。"
        "从分钟计数重新聚合得到的半小时平均请求率已与已确认raw_rates.csv逐项核对一致。",
        "### 可用于论文的设置表述（中文）",
        "我们利用Huawei FaaS与BurstGPT请求日志构造24小时trace-derived需求。"
        "对每个workload，取其最小SLO可行MIG profile上的最大实测吞吐，分别在视觉和语言组内取算术平均，"
        "并将两组的统一平均请求率取整为220和0.5 req/s。各条trace以固定倍率缩放至对应均值，保留时间变化形状。"
        "请求率按一分钟统计，每个规划窗口以窗口内峰值作为需求输入。半小时和一小时设置分别包含48和24轮，"
        "共享相同的底层请求流和缩放系数。四种方法均从空集群开始，并独立继承各自上一轮目标分配。"
        "该实验使用已知窗口峰值进行离线规划，不评估在线预测准确性或秒级突发处理能力。",
        "## 4. 方法与指标",
        "四方法共享7-workload、84-option实测多batch SLO可行catalog。SliceWise使用当前Stage1/2；"
        "Affinity保留优先+Parva残余；Parva使用target-to-source exact remapping；Jorm使用configuration similarity guided mapping。"
        "同一频率中输入完全相同，各方法R1从空源开始，之后独立继承自己的target。"
        "两个频率的第一轮需求可以不同，不强迫其初始target相同。",
        "GPU-hours=sum(target GPU count * 窗口小时数)，不含转换临时设备。"
        "edits=source_instances+target_instances-2*preserved，累计包含R1初始化。"
        "pooled preservation=sum preserved/sum source，排除空源R1，不是每轮百分比平均。"
        "保留位置按GPU ID、slice范围、physical profile与workload一致计数，不要求batch相同；"
        "它不等价于配置完全不变或实际执行成本为零。"
        "不同方法各自source不同，分母不同；跨频率也有不同保留机会，保留率不用于直接推导迁移时延。"
        "碎片包含usable+unusable slice，不包含已分配实例内的吞吐余量。",
        "## 5. 汇总结果", report.table(summary)]
    for minutes, frame in frames.items():
        subset = summary[summary.interval_minutes == minutes].set_index("method")
        sw = subset.loc["ours"]
        comparisons = []
        for method in style.METHODS[1:]:
            base = subset.loc[method]
            comparisons.append(dict(method=method, gpu_hours_vs_sw_pct=100*(base.gpu_hours/sw.gpu_hours-1),
                edits_vs_sw_pct=100*(base.total_edits/sw.total_edits-1),
                preservation_minus_sw_pp=base.pooled_preservation_pct-sw.pooled_preservation_pct))
        comp = pd.DataFrame(comparisons)
        comp.to_csv(REPORTS / f"{minutes}min_relative_to_sw.csv", index=False)
        parts += [f"### {minutes}分钟相对SliceWise", report.table(comp),
            f"{len(frame)}个target全部通过需求覆盖、最终physical profile/batch的mu、GPU ID唯一、slot不重叠、"
            "边界和合法MIG layout检查；各方法链式source与其上轮target逐项一致。"
            "本轮未做完整Stage3执行安全/到达审计，不能据此声称全部迁移均可执行或实测零亏空。",
            "当前求解协议：`"+json.dumps(configurations[minutes]["solver"])+"`。",
            "当前planner目标元数据：`"+json.dumps(configurations[minutes]["planner"])+"`。"]
        for method in style.METHODS[1:]:
            base = subset.loc[method]
            parts.append(f"{style.LABELS[method]}：相对SliceWise的GPU-hours差值为{base.gpu_hours-sw.gpu_hours:+.1f}，"
                         f"edits差值为{int(base.total_edits-sw.total_edits):+d}，汇总保留率差值为"
                         f"{base.pooled_preservation_pct-sw.pooled_preservation_pct:+.2f}个百分点。"
                         f"保留率分母分别为{int(base.source)}与{int(sw.source)}个source placement，"
                         "不应仅凭保留率判断累计编辑量或转换时延。")
    if len(frames) == 2:
        comparisons = []
        for method in style.METHODS:
            rows = summary[summary.method == method].set_index("interval_minutes")
            comparisons.append(dict(method=method, extra_gpu_hours_60_minus_30=rows.loc[60,"gpu_hours"]-rows.loc[30,"gpu_hours"],
                edits_change_60_minus_30=rows.loc[60,"total_edits"]-rows.loc[30,"total_edits"]))
        comp = pd.DataFrame(comparisons)
        comp.to_csv(REPORTS / "frequency_comparison.csv", index=False)
        parts += ["## 6. 规划频率对比", report.table(comp),
                  "这里同时改变规划次数与峰值容量的保持时长。不能把差异只归因为迁移次数；"
                  "一小时target要覆盖整小时内每个workload的峰值，而各峰值不一定同时发生。"]
    parts += ["## 7. 可用图与复现",
        f"图目录：`{FIGURES}`。每个频率分别提供GPU轨迹、累计edits、保留率、总碎片四张独立PDF。"
        f"single_column为3.35×1.78英寸、自带单行legend；half_column为{half_column.WIDTH:g}×{half_column.HEIGHT:g}英寸（写到 {half_column.DIR.name}）、另附单行legend.pdf供LaTeX拼接。"
        "颜色/线型沿用4.2/旧4.3，不加灰色阴影；两个频率对应指标共用纵轴范围。preview.png仅供预览，不是论文拼图文件。"
        "R0仅为GPU图上的空源起点，不计入任何统计；R1是初始化且edits不为零。",
        "生成输入：`.venv/bin/python eval/build_section4_3_peak_trace.py`。"
        "求解：`env GRB_LICENSE_FILE=/Users/weiyiqin/Downloads/gurobi.lic .venv/bin/python eval/run_mixed_public_trace.py "
        "--input eval/results/section4_3_peak_trace_20260925/30min`（60min同理）。"
        "重画及报告：`.venv/bin/python eval/report_section4_3_peak_trace.py`，不调用求解器。",
        "## 8. 结论边界与自检",
        "本次只有一个24小时组合；ViT seed用于输入选择，不是五条独立实验序列，不报告误差线或总体显著性。"
        "窗口峰值是离线已知输入，不是在线预测结果；一分钟峰值也不能保证秒级突发与端到端SLO。"
        "trace稀疏类别的单分钟计数乘以固定系数可产生较高峰值，本实验不作平滑或删峰。"
        "这些是目标质量与逻辑链式演化结果，无新集群执行、无Stage3时延结论。"
        "同一资源数/较少edits不能直接推出更短DAG关键路径。"
        "旧五seed数字、暂停的平均窗口实验以及未采用的16等效GPU定标均不得混入此次结果。"]
    (REPORTS / "4.3-results.md").write_text("\n\n".join(parts)+"\n")
    print(summary.to_string(index=False))
    print(REPORTS / "4.3-results.md")


if __name__ == "__main__":
    main()

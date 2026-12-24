#!/usr/bin/env python3
"""Every saturated replica: delivered/profiled vs mean SM clock, one axes.

Same windows and condition legend as plot_clock.py, but every runtime that
completed requests in a window is drawn, not only the ViT 1g target: ViT
replicas filled, other models hollow and labelled at their cluster.

Usage: plot_clock_all.py <main run dir> <diffmodel run dir>   (needs matplotlib)
Writes <main run>/analysis/all_models_clock.png.
"""
import csv
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib import font_manager

from plot_clock import GROUPS  # same condition colours and markers (sets Noto CJK where installed)

if "CJK" not in str(plt.rcParams["font.family"]):  # e.g. macOS, which has no Noto CJK
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Hiragino Sans GB", "PingFang SC", "Heiti TC", "Arial Unicode MS"):
        if name in available:
            plt.rcParams["font.family"] = name
            break

MODEL_NAMES = {"vgg16_image": "VGG16", "resnet50_image": "ResNet50", "gpt2_p64_o64": "GPT-2", "gpt2_p512_o512": "GPT-2",
               "llama_p1024_o128": "Llama", "llama_p2048_o64": "Llama"}
# label position (MHz, ratio) per (model option, condition) cluster of hollow points
LABEL_AT = {("GPT-2 1g b1", "LLM 邻居"): (1335, 1.018), ("Llama 2g b1", "LLM 邻居"): (1335, 0.984),
            ("GPT-2 1g b1", "校准混合负载"): (1222, 1.012), ("VGG16 2g b16", "校准混合负载"): (1296, 0.940),
            ("ResNet50 1g b16", "VGG16 / ResNet50 邻居"): (1262, 0.966),
            ("VGG16 1g b16", "VGG16 / ResNet50 邻居"): (1236, 0.913)}


def main() -> None:
    rows = []
    for d in sys.argv[1:]:
        rows += [r for r in csv.DictReader((Path(d) / "analysis" / "windows.csv").open())
                 if r["part"] != "resnet" and r["sm_mhz"] and r["over_profiled"] and int(r["completed"] or 0) > 0]
    fig, ax = plt.subplots(figsize=(8.2, 5.4), dpi=160)
    ax.plot([1180, 1420], [1180 / 1410, 1420 / 1410], color="#8a8983", lw=1.2, ls="--", zorder=1)
    ax.text(1395, 1395 / 1410 - 0.022, "时钟 / 1410", color="#5f5e5a", fontsize=9, ha="center")
    clusters: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for label, pred, color, marker in GROUPS:
        vit = [(float(r["sm_mhz"]), float(r["over_profiled"])) for r in rows if pred(r) and r["workload"] == "vit_base_image"]
        other = [r for r in rows if pred(r) and r["workload"] != "vit_base_image"]
        if vit:
            ax.scatter(*zip(*vit), s=40, color=color, marker=marker, edgecolor="white", linewidth=0.8, zorder=3, label=label)
        if other:
            pts = [(float(r["sm_mhz"]), float(r["over_profiled"])) for r in other]
            ax.scatter(*zip(*pts), s=40, facecolor="white", marker=marker, edgecolor=color, linewidth=1.4, zorder=4,
                       label=None if vit else label)
            for r, p in zip(other, pts):
                clusters.setdefault((f"{MODEL_NAMES[r['workload']]} {r['profile']} b{r['batch']}", label), []).append(p)
    for (name, group), pts in clusters.items():
        x, y = statistics.median(p[0] for p in pts), statistics.median(p[1] for p in pts)
        tx, ty = LABEL_AT.get((name, group), (x + 6, y + 0.01))
        ax.annotate(name, (x, y), (tx, ty), fontsize=8.5, color="#3d3d3a", va="center",
                    arrowprops=dict(arrowstyle="-", color="#a8a7a1", lw=0.7, shrinkB=4))
    ax.text(0.99, 0.02, "实心：ViT（1g/2g/4g，b1/b16）  空心：其他模型", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8.5, color="#5f5e5a")
    ax.set_xlabel("窗口内 SM 时钟均值（MHz，DCGM）")
    ax.set_ylabel("delivered / profiled")
    ax.set_xlim(1180, 1420)
    ax.set_ylim(0.84, 1.03)
    ax.grid(color="#e4e3dd", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("node1-gpu1：各副本的吞吐与 SM 时钟", fontsize=12, loc="left")
    fig.tight_layout()
    out = Path(sys.argv[1]) / "analysis" / "all_models_clock.png"
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()

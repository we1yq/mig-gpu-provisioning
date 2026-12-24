#!/usr/bin/env python3
"""ViT 1g target: delivered/profiled vs mean SM clock, one point per window.

Usage: plot_clock.py <main run dir> <diffmodel run dir>   (needs matplotlib)
Reads <run>/analysis/windows.csv (analyze_contention.py) of both runs and
writes <main run>/analysis/vit_clock.png.
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in font_manager.findSystemFonts():
    if "NotoSansCJK-Regular" in f:
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break

# reference categorical palette (dataviz skill, light mode), fixed order; shape is the secondary encoding
GROUPS = [  # (label, predicate, colour, marker)
    ("单独运行，锁频", lambda r: r["part"] == "lock", "#2a78d6", "o"),
    ("邻居空闲", lambda r: r["condition"] == "idle", "#eb6834", "s"),
    ("LLM 邻居", lambda r: r["condition"] == "llm", "#1baf7a", "^"),
    ("校准混合负载", lambda r: r["condition"] == "mix", "#eda100", "D"),
    ("ViT b16 邻居（4 种 layout）", lambda r: r["condition"] == "vision", "#e87ba4", "v"),
    ("VGG16 / ResNet50 邻居", lambda r: r["condition"] == "vision-other-models", "#008300", "P"),
]


def main() -> None:
    rows = []
    for d in sys.argv[1:]:
        rows += [r for r in csv.DictReader((Path(d) / "analysis" / "windows.csv").open())
                 if r["role"] == "target" and r["workload"] == "vit_base_image" and r["sm_mhz"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, dpi=160)
    for ax, batch in zip(axes, ("16", "1")):
        ax.plot([1180, 1420], [1180 / 1410, 1420 / 1410], color="#8a8983", lw=1.2, ls="--", zorder=1)
        ax.text(1392, 1392 / 1410 - 0.03, "时钟 / 1410", color="#5f5e5a", fontsize=9, ha="center")
        for label, pred, color, marker in GROUPS:
            pts = [(float(r["sm_mhz"]), float(r["over_profiled"])) for r in rows if r["batch"] == batch and pred(r)]
            if pts:
                ax.scatter(*zip(*pts), s=46, color=color, marker=marker, edgecolor="white", linewidth=0.8, zorder=3,
                           label=label)
        ax.set_title(f"ViT 1g b{batch}", fontsize=11, loc="left")
        ax.set_xlabel("窗口内 SM 时钟均值（MHz，DCGM）")
        ax.set_xlim(1180, 1420)
        ax.set_ylim(0.83, 1.02)
        ax.grid(color="#e4e3dd", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("delivered / profiled")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("node1-gpu1：目标 ViT 的吞吐损失与 SM 时钟", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    out = Path(sys.argv[1]) / "analysis" / "vit_clock.png"
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()

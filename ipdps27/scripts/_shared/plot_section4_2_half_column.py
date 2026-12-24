"""Half-column target-quality trial, separate from the existing paper panels."""
from pathlib import Path

import pandas as pd
from PIL import Image
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

import plot_sections_4_2_4_3 as style
import half_column
import rerun_paths as rp

ROOT = Path(__file__).resolve().parent
OUT = half_column.folder("section4_2_half_column")  # earlier 1.10-in panels: rp.figures("4.2/half_column", ...)


def main():
    source = rp.quality_run()
    data = pd.read_csv(source / "summary.csv")
    plt = style.setup_matplotlib()
    plt.rcParams.update({"font.size": 6.5, "axes.labelsize": 6.5,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
    panel_width, panel_height = half_column.WIDTH, half_column.HEIGHT
    style.PANEL_SIZE = (panel_width, panel_height)
    OUT.mkdir(parents=True, exist_ok=True)
    panels = []

    def finish(fig):
        fig.subplots_adjust(left=.29, right=.985, bottom=.13, top=.985)
        for ax in fig.axes:
            ax.tick_params(length=2, width=.5, pad=1)
            ax.spines["left"].set_linewidth(.5)
            ax.spines["bottom"].set_linewidth(.5)

    def capture(fig, stem, _plt):
        panels.append((fig, stem))

    style.finish_panel = finish
    style.save = capture
    for column, label, stem, percent in [
        ("gpu_count", "Target GPUs", "gpu_count", False),
        ("preservation_rate", "Preservation", "preservation", True),
    ]:
        style.plot_grouped_bars(data, column=column, ylabel=label, stem=stem, percent=percent, plt=plt)

    for fig, stem in panels:
        if stem == "gpu_count":
            fig.axes[0].set_yticks([0, 5, 10, 15, 20, 25])
        if stem == "preservation":
            # Percent in the axis label, plain numbers on the ticks, as in the other paper panels.
            fig.axes[0].set_ylabel("Preservation (%)")
            fig.axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f}"))

    # Shared margins sized for the larger labels keep the plotting boxes identical.
    for _ in range(3):
        positions = []
        for fig, _ in panels:
            fig.canvas.draw()
            ax = fig.axes[0]
            box = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
            pos = ax.get_position()
            positions.append((pos.x0+.01/panel_width-box.x0, pos.y0+.01/panel_height-box.y0,
                              pos.x1+1-.01/panel_width-box.x1, pos.y1+1-.01/panel_height-box.y1))
        left, bottom = max(p[0] for p in positions), max(p[1] for p in positions)
        right, top = min(p[2] for p in positions), min(p[3] for p in positions)
        for fig, _ in panels:
            fig.axes[0].set_position([left, bottom, right-left, top-bottom])
    for fig, stem in panels:
        fig.canvas.draw()
        box = fig.axes[0].get_tightbbox(fig.canvas.get_renderer())
        assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.width and box.y1 <= fig.bbox.height
        fig.savefig(OUT / f"{stem}.pdf")
        fig.savefig(OUT / f"{stem}.png", dpi=300)
        plt.close(fig)
    handles = [Patch(facecolor=style.COLORS[m], edgecolor="black", linewidth=.24) for m in style.METHODS]
    half_column.legend(handles, [style.LABELS[m] for m in style.METHODS], OUT / "legend",
                       handlelength=1.0, columnspacing=.8, handletextpad=.3)
    preview = Image.new("RGB", (1005, 396), "white")
    for stem, xy in [("legend", (0, 0)), ("gpu_count", (0, 66)), ("preservation", (510, 66))]:
        with Image.open(OUT / f"{stem}.png") as im:
            preview.paste(im.convert("RGB"), xy)
    preview.save(OUT / "preview.png")
    print(OUT)


if __name__ == "__main__":
    main()

"""Size and output folder of the paper's half-column panels (2026-10-01).

Two panels sit side by side in one 3.35-inch column.  They use the 5:3 aspect
of the SLO-filter panels (plot_catalog_slo_lines.py, 1.75 x 1.05 in): 1.65 x
0.99 in.  They are written to DIR, under the name of the folder the earlier
1.10-inch panels used, with unchanged file names; the earlier panels stay
where they were.
"""
from pathlib import Path

WIDTH = 1.65
HEIGHT = 0.99
import rerun_paths as rp
DIR = rp.figures("paper", "unused")


def folder(name: str) -> Path:
    path = DIR / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def fit(fig, ax, pad_in: float = 0.012) -> None:
    """Fit the axes to the canvas so its decorations end pad_in from each edge
    (as plot_trace_refresh_4_5_paper.save_panel does)."""
    for _ in range(6):
        fig.canvas.draw()
        box = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        pos = ax.get_position()
        padx, pady = pad_in / fig.get_figwidth(), pad_in / fig.get_figheight()
        left, right = pos.x0 + padx - box.x0, pos.x1 + 1 - padx - box.x1
        bottom, top = pos.y0 + pady - box.y0, pos.y1 + 1 - pady - box.y1
        ax.set_position([left, bottom, right - left, top - bottom])


# Shared legends: one column wide, not cropped, one font size, so that every
# legend shows the same text size whether LaTeX includes it at \columnwidth or
# at its natural size.
LEGEND_SIZE = (3.35, 0.20)
LEGEND_FONTSIZE = 6.5


def legend(handles, labels, path: Path, **kwargs) -> None:
    """Write a one-row legend as path.pdf and path.png (path without suffix)."""
    import matplotlib.pyplot as plt
    kwargs.setdefault("ncol", len(labels))
    fig = plt.figure(figsize=LEGEND_SIZE)
    leg = fig.legend(handles, labels, loc="center", frameon=False, fontsize=LEGEND_FONTSIZE, **kwargs)
    fig.canvas.draw()
    box = leg.get_window_extent(fig.canvas.get_renderer())
    assert box.x0 >= 0 and box.x1 <= fig.bbox.width and box.y0 >= 0 and box.y1 <= fig.bbox.height, path
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(fig)

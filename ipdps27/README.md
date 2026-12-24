# IPDPS 2027 paper artifact

Everything needed to redraw the paper's figures from saved results, or to
re-run an experiment from scratch, lives in this folder. It does not depend
on anything outside `ipdps27/`.

```
ipdps27/
├── algorithms/   # SliceWise and the three baselines
├── data/
│   ├── input/    # the trace/catalog/scenario inputs every experiment solves against
│   └── result/   # per-experiment saved results, paired with the paper figure(s) drawn from them
├── scripts/      # run_experiments.py, plot_figures.py, analyze_live.py, scripts/_shared/
└── outputs/      # anything you generate below lands here, not under data/
```

`data/result/<experiment>/` holds that experiment's saved data, its paper
figure PDF(s), and (under a `scripts/` subfolder) a read-only copy of the
script(s) that produced them — so you can see what made a figure without
hunting through `scripts/_shared/`. Those are reference copies only; the
scripts that actually run live in `scripts/_shared/` and are invoked through
`run_experiments.py` / `plot_figures.py` below.

## Redraw a figure (no GPU, no solver)

```bash
cd ipdps27
python3 -m venv .venv && source .venv/bin/activate
pip install -r algorithms/slicewise/requirements.txt
python scripts/plot_figures.py --only target_quality   # or: trace, joint, ablation, scalability, live, all
```

Output goes to `outputs/figures/` (named like `fig06a_gpu_count.pdf`).
Compare it against the matching file in `data/result/<experiment>/` — it's
drawn from the same saved data, so it should look the same (PDF bytes can
differ slightly by matplotlib version).

## Re-run an experiment

Needs a Gurobi license (`GRB_LICENSE_FILE`); see [the parent repo's profiling
notes](../profiling/README.md) if you also want to rebuild the throughput
catalog from scratch.

```bash
python scripts/run_experiments.py target_quality --output outputs/rerun_target_quality
python scripts/plot_figures.py --only target_quality --results outputs/rerun_target_quality
```

`run_experiments.py` never writes into `data/` — it always writes to a new
directory you name with `--output`. Valid experiment names: `target_quality`,
`trace`, `joint`, `ablation`, `scalability`, `transitions`, `smoke` (a fast
check that the environment works, not a paper result).

## Live cluster experiment (Fig. 12, IV-E)

```bash
python scripts/analyze_live.py --actions-only   # recompute Fig. 12 from saved plans/requests
```

Re-running this on an actual MIG cluster, rather than recomputing from the
saved run, isn't packaged as a single command yet — see
[open items](../docs/artifact/OPEN_ITEMS.md).

## Which figure is which

| Figure | Lives in | Run with |
| --- | --- | --- |
| Fig. 3, throughput | `data/result/profiling/` | `plot_figures.py --only profiling` |
| Fig. 5 / IV-A, demand | `data/result/trace/` (reads `data/input/trace/`) | `plot_figures.py --only demand` |
| Fig. 6 / IV-B, target quality | `data/result/target_quality/` | `--only target_quality` |
| Fig. 7 / IV-B, chained trace | `data/result/trace/` | `--only trace` |
| Fig. 8 / IV-C, joint vs. staged | `data/result/joint/` | `--only joint` |
| Figs. 9–10 / IV-C, ablations | `data/result/ablation/`, `data/result/transitions/` | `--only ablation` |
| Fig. 11 / IV-D, scalability | `data/result/scalability/`, `data/result/dag_scale/` | `--only scalability` |
| Fig. 12 / IV-E, live execution | `data/result/live/` | `--only live` or `analyze_live.py` |
| IV-F, contention and α=0.85 | `data/result/sensitivity/` | see [open items](../docs/artifact/OPEN_ITEMS.md) — not yet a single command |

Full paper-element-by-paper-element coverage (including what's still missing)
is in [the paper map](../docs/artifact/PAPER_MAP.md).

## Supplementary figures

A few results were measured for the paper but cut for space (the 60-minute
trace variant, DAG width/depth, the other profiled workloads, live round
makespan). Each lives next to the regular paper figure for the same
experiment in `data/result/<experiment>/`, not in a separate folder — see
[`data/result/SUPPLEMENTARY.md`](data/result/SUPPLEMENTARY.md) for what each
one is, where it comes from, and what was left out as genuinely superseded.

## Rebuttal / camera-ready

Reserved — nothing here yet. Experiments run for the rebuttal are kept
elsewhere until the camera-ready manuscript assigns them a figure number;
see [open items](../docs/artifact/OPEN_ITEMS.md).

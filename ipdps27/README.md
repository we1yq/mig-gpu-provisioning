# IPDPS 2027 paper artifact

This folder contains the paper's algorithms, inputs, saved results and figure
scripts. Start by redrawing a figure from the saved results.

```
ipdps27/
├── algorithms/   # SliceWise and the three baselines
├── data/
│   ├── input/    # the pushtrace/catalog/scenario inputs every experiment solves against
│   └── result/   # per-experiment saved results, paired with the paper figure(s) drawn from them
├── scripts/      # run_experiments.py, plot_figures.py, analyze_live.py, scripts/_shared/
└── outputs/      # anything you generate below lands here, not under data/
```

Each `data/result/<experiment>/` contains the saved result, the submitted
figure PDF and a copy of the source scripts. Use the commands below to run
the scripts; their shared implementation is in `scripts/_shared/`.

## Redraw a figure (no GPU, no solver)

```bash
cd ipdps27
python3 -m venv .venv && source .venv/bin/activate
pip install -r algorithms/slicewise/requirements.txt
python scripts/plot_figures.py --only target_quality   # or: trace, joint, ablation, scalability, live, all
```

Find the new PDF in `outputs/figures/` and the submitted version in the
corresponding `data/result/<experiment>/` folder.

## Re-run an experiment

Set up a Gurobi license (`GRB_LICENSE_FILE`) before rerunning an experiment.

```bash
python scripts/run_experiments.py target_quality --output outputs/rerun_target_quality
python scripts/plot_figures.py --only target_quality --results outputs/rerun_target_quality
```

Choose a new directory with `--output`. Other experiment names are `trace`,
`joint`, `ablation`, `scalability` and `transitions`; `smoke` is a quick setup
check.

## Analyze the saved live experiment (Fig. 12, IV-E)

```bash
python scripts/analyze_live.py --actions-only  # action-duration table
python scripts/plot_figures.py --only live     # Fig. 12 PDF
```

Run `python scripts/analyze_live.py` without `--actions-only` for the request
outcomes and capacity analysis. Cluster setup is covered separately in the
[main README](../README.md).

## Which figure is which

| Figure | Lives in | Run with |
| --- | --- | --- |
| Figs. 1, 2, 4, diagrams | `data/result/diagrams/` | Open the submitted PDFs |
| Fig. 3, throughput | `data/result/profiling/` | `plot_figures.py --only profiling` |
| Fig. 5 / IV-A, demand | `data/result/trace/` (reads `data/input/trace/`) | `plot_figures.py --only demand` |
| Fig. 6 / IV-B, target quality | `data/result/target_quality/` | `--only target_quality` |
| Fig. 7 / IV-B, chained trace | `data/result/trace/` | `--only trace` |
| Fig. 8 / IV-C, joint vs. staged | `data/result/joint/` | `--only joint` |
| Figs. 9–10 / IV-C, ablations | `data/result/ablation/`, `data/result/transitions/` | `--only ablation` |
| Fig. 11 / IV-D, scalability | `data/result/scalability/`, `data/result/dag_scale/` | `--only scalability` |
| Fig. 12 / IV-E, live execution | `data/result/live/` | `--only live`; use `analyze_live.py` for tables |
| IV-F, contention and α=0.85 | `data/result/sensitivity/`, `data/result/live/alpha085/` | Saved data and analysis scripts |

The [paper map](../docs/artifact/PAPER_MAP.md) also covers results reported in
the text and Tables I–II.

## Supplementary figures

A few additional plots accompany the saved results: the 60-minute trace, DAG
structure, other profiled workloads and live round durations. See
[`data/result/SUPPLEMENTARY.md`](data/result/SUPPLEMENTARY.md).

## Rebuttal / camera-ready

Additional camera-ready experiments will be added after their figure numbers
are final.

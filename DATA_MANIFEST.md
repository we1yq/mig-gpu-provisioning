# Experiment Data Manifest

This repository contains the final inputs and primary measurements used by the
released experiments.

## Included

- `profiling/*/raw-samples.csv`: final raw profile measurements from
  the three A100 GPUs.
- `profiling/executor_deployments.json` and `runtimes.json`: the runtime
  and deployment descriptions used for the profile.
- `profiling/catalog_report.csv`: per-GPU rates and the final catalog
  calculation report.
- `k8s-extension-go/experiments/three-gpu-live/catalog.csv`:
  final live-experiment catalog.
- `catalog_mu093.csv`: the explicitly documented 0.93 capacity
  sensitivity variant.
- `selected_demand.csv`: final twelve-round demand input for the three-GPU
  experiment.
- `ipdps27/data/input/trace/{30min,60min}/`: final window-peak demand
  sequences and sanitized provenance for the paper experiments.
- `ipdps27/data/input/controlled/`: the 18 final T0--T5 planner inputs used
  for the controlled comparison, and the source/target allocations for each
  T0--T5 transition case.
- `ipdps27/data/input/scalability/`: the final input and source allocation
  for every D1, D2, and D3 scalability case.
- `ipdps27/data/input/catalog.csv`: the serving-options catalog every
  experiment solves against.
- `ipdps27/data/input/SHA256SUMS`: checksums for every released experiment
  input.
- `ipdps27/data/result/`: per-experiment saved results, each paired with the
  exact paper figure PDF(s) drawn from it and the script(s) that produced it.
  See [`ipdps27/README.md`](ipdps27/README.md) for how to redraw or re-run
  them.

## Submitted-paper alignment and incomplete packaging

See [the paper map](docs/artifact/PAPER_MAP.md) for Figures 1–12, Tables I–II,
and experiments reported in prose. This manifest lists the inputs/measurements
currently packaged; it does not certify complete reproduction of every paper
result. The α=0.85 correction and its live-run data are packaged under
`ipdps27/data/result/live/alpha085/` and used by `ipdps27/scripts/analyze_live.py`;
the `catalog_mu093.csv` below is the older, superseded 0.93 variant, kept
only for provenance. Contention traces (IV-F) are not yet packaged as a
runnable experiment — see [open items](docs/artifact/OPEN_ITEMS.md).

The standalone names `catalog_mu093.csv` and `selected_demand.csv`
above are relative to `k8s-extension-go/experiments/three-gpu-live/`.

Original inputs, selected raw measurements and exact figure source data must
remain available even when intermediate plots or exploratory results are
removed. Camera-ready/rebuttal additions are pending author selection.

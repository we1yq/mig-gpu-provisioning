# Public data manifest

This export keeps final inputs and primary measurements while excluding data
created only during development or as an intermediate processing step.

## Included

- `profile/newest_v3/*/raw-samples.csv`: final raw profile measurements from
  the three A100 GPUs.
- `profile/newest_v3/executor_deployments.json` and `runtimes.json`: the runtime
  and deployment descriptions used for the profile.
- `profile/newest_v3/catalog_report.csv`: per-GPU rates and the final catalog
  calculation report.
- `k8s-extension-go/experiments/three-gpu-live/catalog_newest_v3.csv`:
  final live-experiment catalog.
- `catalog_newest_v3_mu093.csv`: the explicitly documented 0.93 capacity
  sensitivity variant.
- `selected_demand.csv`: final twelve-round demand input for the three-GPU
  experiment.
- `eval/inputs/trace/{30min,60min}/`: final window-peak demand sequences and
  sanitized provenance from the final `newest_v3` rerun.
- `eval/inputs/controlled/section2a/`: the 18 final T0--T5 planner inputs used
  for the controlled comparison.
- `eval/inputs/controlled/transitions/`: the final source and three target
  allocations for each T0--T5 transition case.
- `eval/inputs/scalability/`: the final input and source allocation for every
  D1, D2, and D3 scalability case.
- `eval/inputs/SHA256SUMS`: checksums for every released experiment input.

## Excluded

- `profile/newest`, `profile/newest_v2`, dated profiles, and legacy profiles.
- Pre-v3 catalogs and exploratory catalog variants.
- Full `cluster_results` directories, Kubernetes snapshots, request logs, and
  generated reports.
- Raw public trace archives and derived per-minute trace tables. Their source
  URLs, hashes, selection rules, and scaling rules remain in the trace
  provenance files.
- The figure-reproduction bundle and vendored upstream algorithm source trees.
- Generated result figures and derived experiment audit tables.
- Python bytecode, caches, ZIP archives, backups, paper drafts, detailed
  experiment notes, and office documents.

The development repository remains the archival source for all excluded data.

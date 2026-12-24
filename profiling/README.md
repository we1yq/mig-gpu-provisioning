# Profiling

This is the final profile used by the released SliceWise catalogs and paper results. 

The profile was collected on three A100 GPUs with the two-process runtime and C6
enabled on both hosts. Vision workloads used two requests in flight, matching
the runtime-router pipeline. Language workloads ran back to back. Catalog
capacity is the minimum, across the three GPUs, of the median wall-clock
completion rate for each serving option.

## Files

- `node2-gpu0/raw-samples.csv`, `node1-gpu0/raw-samples.csv`, and
  `node1-gpu1/raw-samples.csv`: primary measurements. The `sentAt` and
  `completedAt` fields use a shared relative-second origin; their differences
  preserve the measured timing without exposing the collection date.
- `executor_deployments.json`: generated runtime deployment descriptions.
- `runtimes.json`: runtime metadata captured during profiling.
- `catalog_report.csv`: per-GPU compute and wall-clock rates used to audit the
  final catalog.
- `run_catalog_profile.py`: live profiling driver.
- `build_catalog.py`: deterministic catalog builder.

From the repository root, regenerate the final catalog with:

```bash
python profiling/build_catalog.py
```

The builder updates the seven YAML profile catalogs under
`k8s-extension-go/planner-engine/app/mock/profile-catalogs/` and writes
`k8s-extension-go/experiments/three-gpu-live/catalog.csv`.

Host names in the samples identify the experimental machines. For a new live
profile, pass infrastructure-specific node addressing through your deployment
environment before running the profiling driver.

# SliceWise

SliceWise adjusts NVIDIA MIG partitions as inference demand changes. It finds
a target allocation using the fewest GPUs, preserves existing replicas where
possible, and plans how to reach that target while maintaining serving capacity.

Code and experiment inputs for **SliceWise: Capacity-Safe Minimum-GPU Reslicing
for Inference Serving on Multi-Instance GPUs**, accepted at IPDPS.

## Try it without a GPU

A useful starting point is to rebuild the throughput catalog from the included
measurements. This shows how the measured performance of each model and MIG
partition becomes an input to the planner. You need Python 3.10 or later;
neither Kubernetes nor Gurobi is needed for this step.

```bash
git clone https://github.com/we1yq/mig-gpu-provisioning.git
cd mig-gpu-provisioning
python3 -m venv .venv
source .venv/bin/activate
pip install PyYAML
python profiling/build_catalog.py
```

Open `k8s-extension-go/experiments/three-gpu-live/catalog.csv` to see
the resulting workload, partition, batch-size and throughput entries. The
script also updates the seven YAML catalogs used by the planner and writes
`profiling/catalog_report.csv` with the per-GPU measurements.
It rebuilds these files in place from the supplied samples.

## Deploy on Kubernetes

The Go control plane in [`k8s-extension-go/`](k8s-extension-go/) runs the
planner against a real cluster; [how the components fit together](k8s-extension-go/docs/components.md)
describes each piece. Manifests are under `k8s-extension-go/manifests/`,
applied in this order:

1. `manifests/build/local-registry.yaml` — an in-cluster image registry;
   the Deployments below pull from it (`localhost:10690/...`). Build each
   component's image into that registry with the matching template in
   `manifests/build/` (kaniko jobs for `migrant-control-plane`,
   `migrant-node-agent`, `migrant-planner-engine`, `migrant-runtime-router`,
   and the model-runtime images).
2. `manifests/base/namespace.yaml`, `manifests/crds/core-crds.yaml` — the
   `or-sim` namespace and the `ArrivalSnapshot`/`MigActionPlan`/
   `PhysicalGpuRegistry` CRDs every other manifest depends on.
3. `manifests/control-plane/` — RBAC, then `cluster-state-manager`,
   `epoch-controller`, `planner-controller`, `transition-executor`.
4. `manifests/node/node-agents.yaml` — the per-GPU-node agent (MIG
   reconfiguration, runtime Deployments).
5. `manifests/deployments/` — `planner-engine` (the Gurobi solver) and
   `runtime-router` (request routing and demand metrics).
6. `manifests/experiments/` — example `ArrivalSnapshot` CRs to drive a run.

This sequence reflects what each manifest depends on, not a tested
one-command install; see [open items](docs/artifact/OPEN_ITEMS.md) for what
hasn't been smoke-tested on a fresh cluster.

## Reproduce the paper

Everything for that lives in [`ipdps27/`](ipdps27/) — start with
[`ipdps27/README.md`](ipdps27/README.md). It's self-contained: redrawing a
figure from the saved data needs no GPU and no solver, and re-running an
experiment only needs a Gurobi license.

Fig. 1, 2 and 4 (illustrations) and the IV-F contention/α=0.85 packaging
are still TODO; see [open items](docs/artifact/OPEN_ITEMS.md) for exactly
what's missing and [the paper map](docs/artifact/PAPER_MAP.md) for coverage
of every figure and table.

## Find the code and data

- [`k8s-extension-go/`](k8s-extension-go/): Kubernetes controllers, executor,
  node agent, router and planner service. See [how the components fit together](k8s-extension-go/docs/components.md).
- [`ipdps27/`](ipdps27/): the paper's algorithms, data, figures and
  reproduction scripts — see above.
- [`profiling/`](profiling/): raw profiling measurements and the catalog
  builder used by the quick start above.

For the complete input list, see the [data manifest](DATA_MANIFEST.md).
Release preparation tasks are tracked in [open items](docs/artifact/OPEN_ITEMS.md).

## License

[Apache License 2.0](LICENSE). External models, traces and Gurobi have their own
licenses and access requirements.

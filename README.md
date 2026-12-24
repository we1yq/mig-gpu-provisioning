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
planner against a real cluster with MIG-capable GPU nodes; [how the
components fit together](k8s-extension-go/docs/components.md) describes each
piece. Every Deployment pulls from an in-cluster registry at
`localhost:10690`, so images have to be built into it first.

```bash
cd k8s-extension-go
kubectl apply -f manifests/base/namespace.yaml
kubectl apply -f manifests/crds/core-crds.yaml
kubectl apply -f manifests/build/local-registry.yaml   # the localhost:10690 registry
```

Build each component's image. `tools/create-build-context-configmap.sh`
packs this whole directory into a ConfigMap that the kaniko Jobs below read
as their Docker build context:

```bash
tools/create-build-context-configmap.sh /tmp/build-context.yaml
kubectl apply -f /tmp/build-context.yaml
```

Each `manifests/build/kaniko-*-template.yaml` is a template: replace the
literal `NODE` placeholder with the hostname of a node in your cluster (the
templates run `hostNetwork: true` so kaniko can reach the registry) and
`kubectl apply -f -` the result, once per component
(`kaniko-control-plane-build-template.yaml`,
`kaniko-node-agent-build-template.yaml`,
`kaniko-planner-engine-build-template.yaml`,
`kaniko-runtime-router-build-template.yaml`, and the model-runtime
templates). For example:

```bash
sed 's/NODE/<your-node-hostname>/g' manifests/build/kaniko-planner-engine-build-template.yaml \
  | kubectl apply -f -
```

Then bring up the rest, which only need `kubectl apply -f`:

```bash
kubectl apply -f manifests/control-plane/        # RBAC + cluster-state-manager,
                                                   # epoch-controller, planner-controller,
                                                   # transition-executor
kubectl apply -f manifests/node/node-agents.yaml  # per-GPU-node agent
kubectl apply -f manifests/deployments/           # planner-engine, runtime-router
```

`manifests/experiments/` has example `ArrivalSnapshot` CRs
(`kubectl apply -f manifests/experiments/<file>.yaml`) to drive a run once
everything above is `Ready`.

**Known gap:** nothing in these manifests mounts a Gurobi license into
`planner-engine` — there's no `Secret`/volume for it anywhere in
`manifests/`. Until that's wired up, `planner-engine` will come up and pass
its `/healthz` probe but any request that actually calls Gurobi will fail
for lack of a license. See [open items](docs/artifact/OPEN_ITEMS.md).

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

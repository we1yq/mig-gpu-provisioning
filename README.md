# MIG GPU Provisioning Artifact

This repository contains the release-ready implementation and final data
needed to inspect and reproduce the SliceWise results.

## Repository layout

- `k8s-extension-go/`: Go/Kubernetes control plane, node agent, device plugin,
  runtime router, model runtime, manifests, and the Python planner service used
  by the Go control plane.
- `profile/newest_v3/`: the final three-GPU profile used by the released
  catalogs. It contains the raw samples, deployment descriptions, runtimes,
  catalog report, and catalog-generation scripts.
- `eval/algorithm/`: SliceWise and baseline evaluation implementations.
- `eval/inputs/`: compact inputs from the final `newest_v3` paper rerun,
  including the 30/60-minute traces, controlled cases, and scalability cases.
- `k8s-extension-go/experiments/kpi-2026/`: self-check scripts for the
  year-2 performance indicators (KPI 3 concurrent training, KPI 9 placement
  throughput).

## Go implementation

The Go module requires Go 1.23.12. To compile and run its unit tests:

```bash
cd k8s-extension-go
go test ./...
```

The system architecture and component responsibilities are documented in
`k8s-extension-go/docs/components.md`. A live deployment additionally requires
Kubernetes, NVIDIA GPUs configured for MIG, the NVIDIA GPU Operator, and a
working Gurobi installation for the planner service.

## Final profile

`profile/newest_v3` is the only profile included in this release. Rebuild the
seven workload catalogs from the repository root with:

```bash
python profile/newest_v3/build_catalog_newest_v3.py
```

This updates the YAML catalogs under
`k8s-extension-go/planner-engine/app/mock/profile-catalogs/` and writes the
compact CSV catalog used by the live experiment.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

## GPU reconfiguration visibility: migctl

Read exported CRDs without connecting to a cluster:

```bash
tools/migctl/migctl --file tools/migctl/examples/demo.json status
tools/migctl/migctl --file tools/migctl/examples/demo.json history
tools/migctl/migctl --file tools/migctl/examples/demo.json explain demo-plan-12
```

This personal concept feature includes a [one-page PRD](docs/migctl/PRD.md),
[5-minute guide](docs/migctl/quickstart.md), and [CRD field mapping](docs/migctl/field-mapping.md).
The sample is synthetic. Missing evidence stays unknown; target GPU reduction
is not a measured resource or cost saving. Python 3.9+ is required; JSON uses
only the standard library, while YAML optionally requires PyYAML.

Run CLI tests with `python3 -m unittest discover -s tools/migctl/tests -v`.

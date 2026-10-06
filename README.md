# MIG GPU Provisioning Artifact

This repository contains the release-ready implementation and the final data
needed to inspect and reproduce the SliceWise results. It is a clean export of
the development repository and starts with no private development history.

## Repository layout

- `k8s-extension-go/`: Go/Kubernetes control plane, node agent, device plugin,
  runtime router, model runtime, manifests, and the Python planner service used
  by the Go control plane.
- `profile/newest_v3/`: the final three-GPU profile used by the released
  catalogs. It contains the raw samples, deployment descriptions, runtimes,
  catalog report, and catalog-generation scripts.
- `eval/algorithm/`: SliceWise and baseline evaluation implementations, without
  vendored upstream source trees.
- `eval/inputs/`: compact inputs from the final `newest_v3` paper rerun,
  including the 30/60-minute traces, controlled cases, and scalability cases.

The export intentionally omits historical profiles, intermediate catalogs,
cluster snapshots, request-level cluster logs, intermediate figure data,
caches, backups, paper drafts, and local documents. See `DATA_MANIFEST.md` for
the exact selection policy.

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

No license has been selected for this release yet. Add a `LICENSE` file before
announcing the repository if you want others to copy, modify, or redistribute
the code.

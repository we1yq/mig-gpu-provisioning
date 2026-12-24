# Final experiment inputs

This directory contains the inputs consumed by the final paper experiments.

## Trace inputs

`trace/30min/demand.csv` contains 48 rounds and `trace/60min/demand.csv`
contains 24 rounds. Each accompanying `provenance.json` records the public
Huawei Cloud and BurstGPT sources, source hashes, workload mapping, scaling,
random seed, aggregation rule, and final demand hash. Local machine paths were
replaced with stable external artifact names for this release.

## Controlled inputs

`controlled/section2a` contains the final serialized planner inputs for the six
controlled cases at the evaluated pool sizes. `controlled/transitions`
contains the final source allocation and three target allocations for every
T0--T5 case.

## Scalability inputs

`scalability` contains the serialized input and source allocation for all final
D1, D2, and D3 cases.

## Catalog

`catalog.csv` is the per-GPU-slice-option throughput/serving catalog every
experiment solves against (read by default via `SLICEWISE_CATALOG_CSV`; see
`scripts/_bootstrap.py`).

The `.pkl` files are Python pickle data produced by this project. Load only the
copies distributed with this repository and verify them with `SHA256SUMS`.

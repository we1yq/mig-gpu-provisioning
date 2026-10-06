# Final experiment inputs

This directory contains only inputs consumed by the final paper experiments.
They were selected from the final `newest_v3` rerun. Development runs and
generated solver outputs are excluded.

## Trace inputs

`trace/30min/demand.csv` contains 48 rounds and `trace/60min/demand.csv`
contains 24 rounds. Each accompanying `provenance.json` records the public
Huawei Cloud and BurstGPT sources, source hashes, workload mapping, scaling,
random seed, aggregation rule, and final demand hash. Local machine paths were
replaced with stable external artifact names for this release.

The raw trace archives and the derived per-minute tables are omitted. They are
not required to run the planner against the released demand sequences.

## Controlled inputs

`controlled/section2a` contains the final serialized planner inputs for the six
controlled cases at the evaluated pool sizes. `controlled/transitions`
contains the final source allocation and three target allocations for every
T0--T5 case.

## Scalability inputs

`scalability` contains the serialized input and source allocation for all final
D1, D2, and D3 cases. Duplicate aliases, target plans, solver outputs, timing
records, and logs are omitted.

The `.pkl` files are Python pickle data produced by this project. Load only the
copies distributed with this repository and verify them with `SHA256SUMS`.

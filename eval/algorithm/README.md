# Evaluation Algorithms

This directory is the clean algorithm root for new experiments. It avoids
depending on the older `4.2`, `4.3`, and `4.4` experiment folders.

## Layout

- `ours/planner_engine/`: planner-engine algorithm snapshot for our method.
  Its Stage 2 target materializer now includes the current-guided implementation
  directly under `target_materializer/`, with the legacy materializer kept as a
  local fallback.
- `baselines/`: Python baseline implementations that can be imported by new
  evaluation scripts.
  - `jormungandr.py`: Jormungandr-style utility-first allocator.
  - `jormungandr_deployer.py`: Jormungandr-style exchange-and-compact deployer
    adaptation.
  - `jormungandr_round.py`: complete Jormungandr planning-round wrapper that
    returns both the allocator target and the transition plan.
  - `parvagpu.py`: ParvaGPU-MIG Python port used by our experiments.
  - `common.py`: shared allocation data structures and MIG configuration
    enumeration utilities.

## Notes

Use the post-cleanup code here for new evaluation work. Vendored upstream
source trees are intentionally excluded from the public artifact.

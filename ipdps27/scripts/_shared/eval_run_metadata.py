from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _git_commit(root: Path) -> str | None:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    value = proc.stdout.strip()
    return value if proc.returncode == 0 and value else None


def gurobi_version() -> str:
    import gurobipy as gp

    return ".".join(str(part) for part in gp.gurobi.version())


def base_run_config(*, root: Path, experiment: str) -> dict[str, Any]:
    from measured_multibatch_catalog import provenance
    return {
        "catalog": {"options_file": str(__import__("os").environ["SLICEWISE_CATALOG_CSV"]), "sha256": __import__("hashlib").sha256(Path(__import__("os").environ["SLICEWISE_CATALOG_CSV"]).read_bytes()).hexdigest()},
        "experiment": experiment,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(root),
        "gurobi_version": gurobi_version(),
        "solver": {
            "threads": 8,
            "seed": 1,
            "mip_gap": 0.0,
            "stage1_time_limit_s": None,
            "stage2_time_limit_s": None,
            "accepted_status": "OPTIMAL",
        },
        "planner": {
            "stage1_objectives": [
                "min_gpu",
                "min_logical_l1_delta",
                "max_elastic_slack",
                "max_remaining_capacity",
            ],
            "stage1_hierarchy": "Gurobi hierarchical multi-objective priorities",
            "dominance_pruning": False,
            "stage2_objective": "exact_workload",
            "stage2_layout_catalog": "fragment_free_physical_layouts",
            "profile_compatibility": {"3g_to_4g": True},
            "stage3": "capacity-safe effect-aware action DAG",
        },
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "solves": [],
    }


def solve_record(*, scenario_id: str, role: str, ours_round: Any) -> dict[str, Any]:
    stage2 = dict(ours_round.state.metadata.get("build_metrics", {}) or {})
    return {
        "scenario_id": scenario_id,
        "role": role,
        "stage1_status": ours_round.milp.get("status"),
        "stage1_optimality_proven": bool(ours_round.milp.get("optimality_proven")),
        "stage1_runtime_sec": float(ours_round.stage1_sec),
        "stage1_gpu_count": int(ours_round.milp.get("gpu_count", ours_round.result.gpu_count)),
        "stage2_status": stage2.get("solver_status"),
        "stage2_optimality_proven": bool(stage2.get("optimality_proven")),
        "stage2_runtime_sec": float(ours_round.stage2_sec),
        "stage2_objective": stage2.get("objective_order", ("exact_workload",)),
    }


def write_run_config(path: Path, config: dict[str, Any]) -> None:
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

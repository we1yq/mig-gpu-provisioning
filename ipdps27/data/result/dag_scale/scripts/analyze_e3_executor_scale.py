"""E3: extract executor-scale DAG structure from saved Section 4.7 plans."""
from __future__ import annotations

import hashlib
import json
import pickle
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import rerun_paths as rp

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT.parents[1] / "algorithms"), str(ROOT.parents[1] / "algorithms/slicewise")]

DATA = rp.results("4.7", "results/final_offline_20260924/4.7")
LIVE = (
    ROOT.parent
    / "k8s-extension-go/experiments/three-gpu-live-20260926/cluster_results/"
    "20260930T154846.076040Z"  # final E1 SliceWise run (E1_FINAL_20260930.md)
)
# Optional log whose wait_instance_drain samples replace the drains of LIVE
# (the paper keeps the drain durations of an earlier run); None uses LIVE's.
DRAIN_ACTIONS: Path | None = None
OUT = rp.results("e3", "results/e3_executor_scale_20260929_fixed_executor")
MIG_ACTIONS = {
    "configure_full_template",
    "configure_partial_profile",
    "clear_template",
    "register_mig_devices",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT.parent, text=True).strip()


def duration_log_paths() -> list[Path]:
    paths = sorted(LIVE.glob("actions_*.jsonl"))
    if not paths and (LIVE / "actions.jsonl").exists():
        paths = [LIVE / "actions.jsonl"]
    return paths


def _completed_durations(path: Path) -> dict[str, list[float]]:
    samples = defaultdict(list)
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        duration = row.get("duration_seconds")
        if row.get("status") != "completed" or duration is None:
            continue
        duration = float(duration)
        if duration >= 0:
            samples[str(row["action_type"])].append(duration)
    return samples


def action_duration_samples() -> dict[str, list[float]]:
    samples = defaultdict(list)
    for path in duration_log_paths():
        for action, values in _completed_durations(path).items():
            samples[action].extend(values)
    if DRAIN_ACTIONS is not None:
        drains = _completed_durations(Path(DRAIN_ACTIONS)).get("wait_instance_drain", [])
        if not drains:
            raise ValueError(f"no completed wait_instance_drain in {DRAIN_ACTIONS}")
        samples["wait_instance_drain"] = drains
    return samples


def longest_paths(nodes: list[dict], weights: dict[str, float]) -> tuple[int, float]:
    by_id = {str(node["id"]): node for node in nodes}
    ordered = sorted(nodes, key=lambda node: (int(node.get("phase", 0)), int(node.get("index", 0))))
    unit = {}
    weighted = {}
    for node in ordered:
        deps = [str(dep) for dep in node.get("dependsOn", [])]
        if any(dep not in unit for dep in deps):
            missing = [dep for dep in deps if dep not in unit]
            raise ValueError(f"DAG order is not topological; missing {missing[:3]}")
        action_type = str(node["action"]["type"])
        unit[str(node["id"])] = 1 + max((unit[dep] for dep in deps), default=0)
        weighted[str(node["id"])] = weights[action_type] + max(
            (weighted[dep] for dep in deps), default=0.0
        )
    return max(unit.values(), default=0), max(weighted.values(), default=0.0)


def plan_metrics(path: Path, duration_medians: dict[str, float]) -> dict:
    plan = pickle.loads(path.read_bytes())
    dag = plan["phased_action_plan"]
    nodes = dag["nodes"]
    action_types = {str(node["action"]["type"]) for node in nodes}
    missing = sorted(action_types - set(duration_medians))
    if missing:
        raise ValueError(f"missing measured durations for {missing}")
    unit_cp, estimated = longest_paths(nodes, duration_medians)
    if unit_cp != int(dag["criticalPathLength"]):
        raise AssertionError("recomputed unit critical path differs from saved DAG")
    width = max((int(phase["nodeCount"]) for phase in dag["phases"]), default=0)
    concurrent_reconfigured = 0
    for phase in dag["phases"]:
        node_ids = set(map(str, phase.get("nodeIds", [])))
        gpu_ids = {
            str(node["action"].get("physical_gpu_id", node["action"].get("gpu_id")))
            for node in nodes
            if str(node["id"]) in node_ids
            and str(node["action"].get("type")) in MIG_ACTIONS
            and node["action"].get("physical_gpu_id", node["action"].get("gpu_id")) is not None
        }
        concurrent_reconfigured = max(concurrent_reconfigured, len(gpu_ids))
    return {
        "primitive_actions": int(dag["nodeCount"]),
        "dag_edges": int(dag["edgeCount"]),
        "dag_width": int(width),
        "critical_path_actions": int(unit_cp),
        "concurrent_reconfigured_gpus": int(concurrent_reconfigured),
        "estimated_makespan_seconds": float(estimated),
        "plan_sha256": sha256(path),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    samples = action_duration_samples()
    medians = {action: statistics.median(values) for action, values in samples.items()}
    duration_rows = [
        {"action_type": action, "samples": len(samples[action]), "median_seconds": medians[action]}
        for action in sorted(medians)
    ]
    pd.DataFrame(duration_rows).to_csv(OUT / "action_duration_medians.csv", index=False)

    source = pd.read_csv(DATA / "results.csv")
    source = source[(source.dimension == "D1") & source.valid].copy()
    rows = []
    for record in source.to_dict("records"):
        path = DATA / f"{record['point']}_plan_{int(record['repeat'])}.pkl"
        if not path.exists():
            raise FileNotFoundError(path)
        row = {
            "point": record["point"],
            "scenario": record["scenario"],
            "target_gpu": int(record["target_gpu"]),
            "repeat": int(record["repeat"]),
        }
        row.update(plan_metrics(path, medians))
        rows.append(row)
    detail = pd.DataFrame(rows)
    if len(detail) != 36 or detail.groupby(["scenario", "target_gpu"]).size().ne(3).any():
        raise AssertionError("expected two D1 mixes x six sizes x three repeats")
    detail.to_csv(OUT / "dag_scale_detail.csv", index=False)
    metrics = [
        "primitive_actions",
        "dag_edges",
        "dag_width",
        "critical_path_actions",
        "concurrent_reconfigured_gpus",
        "estimated_makespan_seconds",
    ]
    summary = detail.groupby(["scenario", "target_gpu"], as_index=False)[metrics].mean()
    summary.to_csv(OUT / "dag_scale_summary.csv", index=False)

    saved_protocol = json.loads((DATA / "protocol.json").read_text())
    protocol = {
        "saved_plan_planner_commit": saved_protocol["git_commit"],
        "analysis_commit": git_commit(),
        "saved_plan_directory": str(DATA),
        "source_results_sha256": sha256(DATA / "results.csv"),
        "plans_analyzed": len(detail),
        "repeats_per_point": 3,
        "dag_width": "maximum number of primitive actions assigned to one dependency phase",
        "concurrent_reconfigured_gpus": (
            "maximum distinct physical GPU IDs in one phase among configure_full_template, "
            "configure_partial_profile, clear_template, and register_mig_devices actions"
        ),
        "estimated_makespan": (
            "weighted DAG critical path using the median duration of each primitive action type "
            "measured on the three-GPU testbed; excludes executor scheduling delay"
        ),
        "duration_logs": [str(path) for path in duration_log_paths()],
        "duration_log_sha256": {
            path.name: sha256(path) for path in duration_log_paths()
        },
        "drain_duration_log": str(DRAIN_ACTIONS) if DRAIN_ACTIONS is not None else None,
        "drain_duration_log_sha256": sha256(Path(DRAIN_ACTIONS)) if DRAIN_ACTIONS is not None else None,
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    main()

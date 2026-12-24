from __future__ import annotations

import argparse
import pickle
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
RESULT_ROOT = ROOT / "results/progressive_churn_simulation"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parents[1] / "algorithms"))
sys.path.insert(0, str(ROOT.parents[1] / "algorithms/slicewise"))

import plan_quality_controlled as pq  # noqa: E402
from baselines.affinity_first import allocate_affinity_first_parvagpu  # noqa: E402
from baselines.common import AllocationResult  # noqa: E402
from baselines.jormungandr_round import plan_jormungandr_round  # noqa: E402
from baselines.parvagpu import allocate_parvagpu_mig  # noqa: E402
from industrial_transition_probe import (  # noqa: E402
    demand,
    fragment_metrics,
    remap_target_gpu_ids,
    source_normalized_workload_preservation,
)
from eval_run_metadata import base_run_config, solve_record, write_run_config  # noqa: E402


METHODS = ("ours", "affinity_first_parvagpu", "parvagpu_mig", "jormungandr")
SEED = 71
DEFAULT_SEEDS = (71, 113, 197, 257, 331)
JITTER = 0.06
HOT_FACTOR_RANGE = (3.0, 8.0)
VALLEY_FACTOR_RANGE = (0.15, 0.40)
VISION_WORKLOADS = ("resnet50_image", "vgg16_image", "vit_base_image")
LANGUAGE_WORKLOADS = (
    "gpt2_p64_o64",
    "gpt2_p512_o512",
    "llama_p1024_o128",
    "llama_p2048_o64",
)
NOMINAL_DEMAND = {
    "resnet50_image": 1300.0,
    "vgg16_image": 700.0,
    "vit_base_image": 650.0,
    "gpt2_p64_o64": 3.0,
    "gpt2_p512_o512": 3.5,
    "llama_p1024_o128": 2.0,
    "llama_p2048_o64": 0.6,
}


def empty_allocation(scenario_id: str = "empty") -> AllocationResult:
    return AllocationResult("empty", scenario_id, True, tuple(), 0.0)


def zero_demand() -> dict[str, float]:
    return {workload: 0.0 for workload in pq.WORKLOADS}


def jitter(row: dict[str, float], rng: random.Random) -> dict[str, float]:
    return {
        workload: max(0.0, float(value) * rng.uniform(1.0 - JITTER, 1.0 + JITTER))
        for workload, value in row.items()
    }


def _demand_for_active(
    active: set[str],
    *,
    scale: float = 1.0,
    hot_workload: str | None = None,
    hot_factor: float | None = None,
) -> dict[str, float]:
    row = zero_demand()
    for workload in active:
        factor = float(scale)
        if workload == hot_workload:
            factor *= float(hot_factor or 1.0)
        row[workload] = float(NOMINAL_DEMAND[workload]) * factor
    return row


def generate_churn_sequence(seed: int) -> list[dict[str, Any]]:
    """Generate one constrained 15-round churn sequence."""

    rng = random.Random(int(seed))
    start_vision = rng.choice(VISION_WORKLOADS)
    start_language = rng.choice(LANGUAGE_WORKLOADS)
    active = {start_vision, start_language}
    remaining = [workload for workload in pq.WORKLOADS if workload not in active]
    rng.shuffle(remaining)
    additions = remaining[:4]
    pending_add = list(additions)
    ready_hot: list[str] = []
    events: list[dict[str, Any]] = [
        {
            "event_type": "initial",
            "event_label": "two-service start",
            "active": sorted(active),
            "demand": _demand_for_active(active),
            "hot_workload": None,
            "hot_factor": None,
            "valley_factor": None,
            "added_workload": None,
            "retired_workload": None,
        }
    ]

    while pending_add or ready_hot:
        choices = []
        if pending_add:
            choices.append("add")
        if ready_hot:
            choices.append("hot")
        choice = rng.choice(choices)
        if choice == "add":
            workload = pending_add.pop(0)
            active.add(workload)
            ready_hot.append(workload)
            events.append(
                {
                    "event_type": "add",
                    "event_label": f"add {workload}",
                    "active": sorted(active),
                    "demand": _demand_for_active(active),
                    "hot_workload": None,
                    "hot_factor": None,
                    "valley_factor": None,
                    "added_workload": workload,
                    "retired_workload": None,
                }
            )
            continue

        workload = rng.choice(ready_hot)
        ready_hot.remove(workload)
        hot_factor = rng.uniform(*HOT_FACTOR_RANGE)
        events.append(
            {
                "event_type": "hot",
                "event_label": f"hot {workload}",
                "active": sorted(active),
                "demand": _demand_for_active(
                    active,
                    hot_workload=workload,
                    hot_factor=hot_factor,
                ),
                "hot_workload": workload,
                "hot_factor": hot_factor,
                "valley_factor": None,
                "added_workload": None,
                "retired_workload": None,
            }
        )
        valley_factor = rng.uniform(*VALLEY_FACTOR_RANGE)
        events.append(
            {
                "event_type": "valley",
                "event_label": f"post-hot valley ({workload})",
                "active": sorted(active),
                "demand": _demand_for_active(active, scale=valley_factor),
                "hot_workload": None,
                "hot_factor": None,
                "valley_factor": valley_factor,
                "added_workload": None,
                "retired_workload": None,
            }
        )

    if len(events) != 13:
        raise RuntimeError(f"seed {seed} generated {len(events)} rounds before retirement, expected 13")
    retired = rng.choice(sorted(active))
    active.remove(retired)
    events.append(
        {
            "event_type": "retire",
            "event_label": f"retire {retired}",
            "active": sorted(active),
            "demand": _demand_for_active(active),
            "hot_workload": None,
            "hot_factor": None,
            "valley_factor": None,
            "added_workload": None,
            "retired_workload": retired,
        }
    )
    final_valley = rng.uniform(*VALLEY_FACTOR_RANGE)
    events.append(
        {
            "event_type": "valley",
            "event_label": "post-retirement valley",
            "active": sorted(active),
            "demand": _demand_for_active(active, scale=final_valley),
            "hot_workload": None,
            "hot_factor": None,
            "valley_factor": final_valley,
            "added_workload": None,
            "retired_workload": None,
        }
    )
    for round_idx, event in enumerate(events):
        event["round"] = round_idx
        event["event"] = f"A{round_idx}"
    validate_churn_sequence(events)
    return events


def validate_churn_sequence(events: list[dict[str, Any]]) -> None:
    if len(events) != 15:
        raise ValueError(f"Expected 15 rounds, got {len(events)}")
    counts = {kind: sum(event["event_type"] == kind for event in events) for kind in {"initial", "add", "retire", "hot", "valley"}}
    expected = {"initial": 1, "add": 4, "retire": 1, "hot": 4, "valley": 5}
    if counts != expected:
        raise ValueError(f"Unexpected event composition: {counts}")
    for idx, event in enumerate(events):
        if len(event["active"]) < 2:
            raise ValueError(f"Round A{idx} has fewer than two active workloads")
        if event["event_type"] == "hot":
            if idx + 1 >= len(events) or events[idx + 1]["event_type"] != "valley":
                raise ValueError(f"Hot round A{idx} is not followed by a valley")
            if event["hot_workload"] not in event["active"]:
                raise ValueError(f"Hot workload missing from active set at A{idx}")
    if events[-2]["event_type"] != "retire" or events[-1]["event_type"] != "valley":
        raise ValueError("Retirement must occur in the late sequence and end with a valley")


def churn_trace() -> list[tuple[str, str, dict[str, float]]]:
    """Compatibility wrapper returning the representative seed-71 sequence."""

    return [
        (event["event"], event["event_label"], dict(event["demand"]))
        for event in generate_churn_sequence(SEED)
    ]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def allocation_row(seed: int, round_idx: int, event_id: str, event_label: str, event_type: str, method: str, result: AllocationResult) -> dict[str, Any]:
    return {
        "trace_seed": int(seed),
        "round": int(round_idx),
        "event": event_id,
        "event_label": event_label,
        "event_type": event_type,
        "method": method,
        "gpu_count": int(result.gpu_count),
        "allocated_slices": int(result.allocated_slices),
        "unused_slices": int(7 * result.gpu_count - result.allocated_slices),
        **fragment_metrics(result),
    }


def similarity_row(seed: int, round_idx: int, event_id: str, event_label: str, event_type: str, method: str, source: AllocationResult, target: AllocationResult) -> dict[str, Any]:
    similarity = pq.allocation_similarity(source, target)
    gpu_pres = pq.gpu_preservation(source, target)
    preservation = source_normalized_workload_preservation(source, target, method=method)
    return {
        "trace_seed": int(seed),
        "round": int(round_idx),
        "event": event_id,
        "event_label": event_label,
        "event_type": event_type,
        "method": method,
        "partition_similarity": float(similarity["partition_similarity"]),
        "exact_workload_similarity": float(similarity["exact_workload_similarity"]),
        **preservation,
        "whole_gpu_preservation": float(gpu_pres["same_gpu_exact_ratio"]),
    }


def parse_seeds(value: str) -> tuple[int, ...]:
    seeds = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not seeds:
        raise ValueError("At least one trace seed is required")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate trace seeds are not allowed: {value}")
    return seeds


def summarize_results(
    out_dir: Path,
    epoch_rows: list[dict[str, Any]],
    similarity_rows: list[dict[str, Any]],
) -> None:
    epoch_by_key = {
        (int(row["trace_seed"]), int(row["round"]), str(row["method"])): row
        for row in epoch_rows
    }
    sim_by_key = {
        (int(row["trace_seed"]), int(row["round"]), str(row["method"])): row
        for row in similarity_rows
    }
    delta_rows: list[dict[str, Any]] = []
    valley_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for seed in sorted({int(row["trace_seed"]) for row in epoch_rows}):
        rounds = sorted({int(row["round"]) for row in epoch_rows if int(row["trace_seed"]) == seed})
        for round_idx in rounds:
            ours_gpu = int(epoch_by_key[(seed, round_idx, "ours")]["gpu_count"])
            for method in METHODS[1:]:
                row = epoch_by_key[(seed, round_idx, method)]
                delta_rows.append(
                    {
                        "trace_seed": seed,
                        "round": round_idx,
                        "event": row["event"],
                        "method": method,
                        "gpu_delta_vs_slicewise": int(row["gpu_count"]) - ours_gpu,
                    }
                )
            if str(epoch_by_key[(seed, round_idx, "ours")].get("event_type")) == "valley":
                for method in METHODS:
                    row = epoch_by_key[(seed, round_idx, method)]
                    valley_rows.append(
                        {
                            "trace_seed": seed,
                            "round": round_idx,
                            "event": row["event"],
                            "method": method,
                            "gpu_count": int(row["gpu_count"]),
                            "gpu_gap_vs_slicewise": int(row["gpu_count"]) - ours_gpu,
                        }
                    )
        for method in METHODS:
            method_epochs = [
                epoch_by_key[(seed, round_idx, method)]
                for round_idx in rounds
            ]
            placement_edits = 0
            for round_idx in rounds:
                if round_idx == 0:
                    continue
                sim = sim_by_key[(seed, round_idx, method)]
                placement_edits += int(sim["source_instances"]) + int(sim["target_instances"]) - 2 * int(
                    sim["preserved_placements_mapped"]
                )
            terminal = method_epochs[-1]
            summary_rows.append(
                {
                    "trace_seed": seed,
                    "method": method,
                    "gpu_rounds_a1_a14": sum(
                        int(row["gpu_count"])
                        for row in method_epochs
                        if int(row["round"]) > 0
                    ),
                    "placement_edits_a1_a14": int(placement_edits),
                    "terminal_gpu_count": int(terminal["gpu_count"]),
                    "terminal_total_fragment_slices": int(terminal["total_fragment_slices"]),
                    "terminal_usable_fragment_slices": int(terminal["usable_fragment_slices"]),
                    "terminal_unusable_fragment_slices": int(terminal["unusable_fragment_slices"]),
                    "terminal_largest_usable_fragment_slices": int(terminal["largest_usable_fragment_slices"]),
                }
            )
    write_csv(out_dir / "gpu_delta_by_round.csv", delta_rows)
    write_csv(out_dir / "valley_gpu_gap.csv", valley_rows)
    write_csv(out_dir / "chained_summary_by_seed.csv", summary_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds",
        default=",".join(str(seed) for seed in DEFAULT_SEEDS),
        help="comma-separated churn-sequence seeds",
    )
    parser.add_argument("--preview-only", action="store_true")
    args = parser.parse_args()
    seeds = parse_seeds(args.seeds)
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    generated = {str(seed): generate_churn_sequence(seed) for seed in seeds}
    if args.preview_only:
        preview_path = RESULT_ROOT / "sequence_preview.json"
        preview_path.write_text(json.dumps(generated, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for seed in seeds:
            print(f"seed={seed}")
            for event in generated[str(seed)]:
                magnitude = event["hot_factor"] if event["event_type"] == "hot" else event["valley_factor"]
                print(
                    f"  {event['event']} {event['event_type']:<7} {event['event_label']}"
                    + (f" factor={magnitude:.3f}" if magnitude is not None else "")
                )
        print(f"Wrote {preview_path}")
        return
    out_dir = RESULT_ROOT / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "targets").mkdir(exist_ok=True)

    feasible_df = pq.build_feasible_option_df()
    options = pq.serving_options_from_df(feasible_df)
    epoch_rows: list[dict[str, Any]] = []
    similarity_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    sequence_rows: list[dict[str, Any]] = []
    run_config = base_run_config(root=ROOT.parent, experiment="4.3_chained_operation")
    run_config["trace_seeds"] = list(seeds)
    run_config["sequence_generator"] = {
        "rounds": 15,
        "event_composition": {"initial": 1, "add": 4, "retire": 1, "hot": 4, "valley": 5},
        "hot_factor_range": list(HOT_FACTOR_RANGE),
        "valley_factor_range": list(VALLEY_FACTOR_RANGE),
        "hot_followed_by_valley": True,
        "retire_round": "A13",
        "terminal_valley_round": "A14",
        "gpu_rounds_scope": "A1-A14",
        "placement_edits_scope": "A1-A14",
    }

    for seed in seeds:
        trace = generated[str(seed)]
        prev_alloc = {method: empty_allocation(f"{method}_initial_empty") for method in METHODS}
        prev_state = None
        prev_demand = zero_demand()

        for event_spec in trace:
            round_idx = int(event_spec["round"])
            event_id = str(event_spec["event"])
            event_label = str(event_spec["event_label"])
            event_type = str(event_spec["event_type"])
            target_demand = dict(event_spec["demand"])
            sequence_rows.append(
                {
                    "trace_seed": int(seed),
                    "round": int(round_idx),
                    "event": event_id,
                    "event_label": event_label,
                    "event_type": event_type,
                    "active_workloads": int(len(event_spec["active"])),
                    "active_workload_names": ";".join(event_spec["active"]),
                    "added_workload": event_spec["added_workload"],
                    "retired_workload": event_spec["retired_workload"],
                    "hot_workload": event_spec["hot_workload"],
                    "hot_factor": event_spec["hot_factor"],
                    "valley_factor": event_spec["valley_factor"],
                    **{f"demand_{workload}": float(target_demand[workload]) for workload in pq.WORKLOADS},
                }
            )
            ours = pq.run_ours_target(
                scenario_id=f"progressive_churn_s{seed}_ours_R{round_idx:02d}_{event_id}",
                demand=target_demand,
                feasible_df=feasible_df,
                prev_state=prev_state,
            )
            run_config["solves"].append(
                solve_record(
                    scenario_id=f"progressive_churn_s{seed}_ours_R{round_idx:02d}_{event_id}",
                    role="chained_target",
                    ours_round=ours,
                )
            )
            affinity_start = time.perf_counter()
            affinity = allocate_affinity_first_parvagpu(
                scenario_id=f"progressive_churn_s{seed}_affinity_R{round_idx:02d}_{event_id}",
                demand=target_demand,
                options=options,
                source_alloc=prev_alloc["affinity_first_parvagpu"],
            )
            affinity_sec = time.perf_counter() - affinity_start
            parva_raw = allocate_parvagpu_mig(
                scenario_id=f"progressive_churn_s{seed}_parva_R{round_idx:02d}_{event_id}",
                demand=target_demand,
                options=options,
            )
            parva = remap_target_gpu_ids(prev_alloc["parvagpu_mig"], parva_raw, method="parvagpu_mig")
            jorm = plan_jormungandr_round(
                scenario_id=f"progressive_churn_s{seed}_jorm_R{round_idx:02d}_{event_id}",
                demand=target_demand,
                options=options,
                source_alloc=prev_alloc["jormungandr"],
                source_demand=prev_demand,
                workload_names=pq.WORKLOADS,
                transition_id=f"progressive_churn_s{seed}_jorm_transition_R{round_idx:02d}_{event_id}",
            )
            jorm_target = remap_target_gpu_ids(
                prev_alloc["jormungandr"],
                jorm["target_allocation"],
                method="jormungandr",
            )

            targets = {
                "ours": ours.result,
                "affinity_first_parvagpu": affinity,
                "parvagpu_mig": parva,
                "jormungandr": jorm_target,
            }
            if not all(target.feasible for target in targets.values()):
                failed = [method for method, target in targets.items() if not target.feasible]
                raise RuntimeError(f"Infeasible targets for seed={seed} round={event_id}: {failed}")
            runtimes = {
                "ours": ours.stage1_sec + ours.stage2_sec,
                "affinity_first_parvagpu": affinity_sec,
                "parvagpu_mig": parva.runtime_sec,
                "jormungandr": jorm["runtime_sec"],
            }
            (out_dir / "targets" / f"s{seed}_R{round_idx+1}.pkl").write_bytes(pickle.dumps(dict(
                sources=prev_alloc, source_state=prev_state, ours=ours, targets=targets,
                source_demand=prev_demand, target_demand=target_demand)))

            for method, target in targets.items():
                epoch_rows.append(
                    allocation_row(seed, round_idx, event_id, event_label, event_type, method, target)
                )
                similarity_rows.append(
                    similarity_row(
                        seed,
                        round_idx,
                        event_id,
                        event_label,
                        event_type,
                        method,
                        prev_alloc[method],
                        target,
                    )
                )
                runtime_rows.append(
                    {
                        "trace_seed": int(seed),
                        "round": int(round_idx),
                        "event": event_id,
                        "event_label": event_label,
                        "event_type": event_type,
                        "method": method,
                        "target_allocation_sec": float(runtimes[method]),
                    }
                )

            print(
                "S{seed} R{idx:02d} {event}: ".format(seed=seed, idx=round_idx, event=event_id)
                + ", ".join(
                    f"{method}={targets[method].gpu_count}g/"
                    f"{fragment_metrics(targets[method])['total_fragment_slices']}f"
                    for method in METHODS
                ),
                flush=True,
            )

            prev_alloc = targets
            prev_state = ours.state
            prev_demand = target_demand
            write_csv(out_dir / "epoch_allocations.csv", epoch_rows)
            write_csv(out_dir / "allocation_similarity.csv", similarity_rows)
            write_csv(out_dir / "target_runtime.csv", runtime_rows)
            write_csv(out_dir / "sequence.csv", sequence_rows)
            write_run_config(out_dir / "run_config.json", run_config)

    write_csv(out_dir / "epoch_allocations.csv", epoch_rows)
    write_csv(out_dir / "allocation_similarity.csv", similarity_rows)
    write_csv(out_dir / "target_runtime.csv", runtime_rows)
    write_csv(out_dir / "sequence.csv", sequence_rows)
    summarize_results(out_dir, epoch_rows, similarity_rows)
    write_run_config(out_dir / "run_config.json", run_config)
    (RESULT_ROOT / "latest_path.txt").write_text(str(out_dir) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field

from .common import (
    AllocationResult,
    GPUAllocation,
    LEGAL_SLOT_PATTERNS,
    PROFILE_SIZE,
    ServingOption,
    WorkloadInstance,
    all_demands_satisfied,
    covered_throughput,
)
from .parvagpu import allocate_parvagpu_mig


SlotKey = tuple[int, int, str]
PlacementKey = tuple[int, int, int, str, str]
RetainedPlacement = tuple[int, WorkloadInstance]


@dataclass
class _GpuBuilder:
    gpu_id: int
    instances: list[WorkloadInstance] = field(default_factory=list)

    @property
    def used_slices(self) -> int:
        return sum(inst.size for inst in self.instances)

    def as_allocation(self) -> GPUAllocation | None:
        if not self.instances:
            return None
        instances = tuple(sorted(self.instances, key=lambda inst: (-inst.size, inst.start, inst.workload)))
        return GPUAllocation(gpu_id=self.gpu_id, instances=instances)


LEGAL_PATTERN_KEYS = {
    frozenset((slot.start, slot.end, slot.profile) for slot in pattern)
    for pattern in LEGAL_SLOT_PATTERNS
}


def allocate_affinity_first_parvagpu(
    *,
    scenario_id: str,
    demand: dict[str, float],
    options: list[ServingOption],
    source_alloc: AllocationResult,
) -> AllocationResult:
    """Retain useful current placements, then use ParvaGPU-MIG for residual demand.

    Retained placements are fixed: the residual allocator may add placements
    around them when the final occupied MIG slots form a legal layout, but it
    cannot move, resize, or replace them.
    """

    started = time.perf_counter()
    option_by_workload_profile = _best_options(options)
    retained, retention_meta = _select_retained_instances(
        demand=demand,
        source_alloc=source_alloc,
        option_by_workload_profile=option_by_workload_profile,
    )
    retained_coverage = Counter()
    for _, inst in retained:
        retained_coverage[inst.workload] += float(inst.mu)

    residual_demand = {
        workload: max(0.0, float(required) - float(retained_coverage.get(workload, 0.0)))
        for workload, required in demand.items()
    }
    residual = allocate_parvagpu_mig(
        scenario_id=f"{scenario_id}_residual",
        demand=residual_demand,
        options=options,
    )
    builders = _builders_with_retained(source_alloc=source_alloc, retained=retained)
    residual_instances = [
        inst
        for gpu in residual.gpus
        for inst in gpu.instances
    ]
    placed_residual = _place_residual_instances(
        builders=builders,
        residual_instances=residual_instances,
        source_gpu_ids={gpu.gpu_id for gpu in source_alloc.gpus},
    )

    gpus = tuple(
        gpu
        for builder in sorted(builders.values(), key=lambda item: item.gpu_id)
        if (gpu := builder.as_allocation()) is not None
    )
    runtime_sec = time.perf_counter() - started
    covered = covered_throughput(gpus)
    feasible = bool(residual.feasible) and all_demands_satisfied(covered, demand)
    feasible = feasible and placed_residual == len(residual_instances)
    return AllocationResult(
        method="affinity_first_parvagpu",
        scenario_id=scenario_id,
        feasible=feasible,
        gpus=gpus,
        runtime_sec=runtime_sec,
        metadata={
            "policy": "retain useful feasible current placements before allocating residual demand",
            "residual_allocator": "ParvaGPU-MIG port",
            "retained_instances": int(len(retained)),
            "feasible_current_instances": int(retention_meta["feasible_current_instances"]),
            "current_instances": int(retention_meta["current_instances"]),
            "residual_instances": int(len(residual_instances)),
            "placed_residual_instances": int(placed_residual),
            "retained_coverage": dict(retained_coverage),
            "covered_throughput": dict(covered),
            "residual_demand": residual_demand,
            "residual_feasible": bool(residual.feasible),
        },
    )


def _best_options(options: list[ServingOption]) -> dict[tuple[str, str], ServingOption]:
    best: dict[tuple[str, str], ServingOption] = {}
    for option in options:
        key = (option.workload, option.profile)
        prev = best.get(key)
        if prev is None or float(option.mu) > float(prev.mu):
            best[key] = option
    return best


def _select_retained_instances(
    *,
    demand: dict[str, float],
    source_alloc: AllocationResult,
    option_by_workload_profile: dict[tuple[str, str], ServingOption],
) -> tuple[list[RetainedPlacement], dict[str, int]]:
    candidates: dict[str, list[tuple[int, WorkloadInstance]]] = {}
    current_instances = 0
    feasible_current_instances = 0
    for gpu in source_alloc.gpus:
        for inst in gpu.instances:
            current_instances += 1
            if float(demand.get(inst.workload, 0.0)) <= 0.0:
                continue
            option = option_by_workload_profile.get((inst.workload, inst.profile))
            if option is None:
                continue
            feasible_current_instances += 1
            retained_inst = WorkloadInstance(
                workload=inst.workload,
                profile=inst.profile,
                start=inst.start,
                end=inst.end,
                batch=option.batch if option.batch is not None else inst.batch,
                mu=float(option.mu),
            )
            candidates.setdefault(inst.workload, []).append((gpu.gpu_id, retained_inst))

    retained: list[RetainedPlacement] = []
    for workload, items in candidates.items():
        remaining = float(demand.get(workload, 0.0))
        for gpu_id, inst in sorted(items, key=lambda item: (item[0], item[1].start, item[1].end)):
            if remaining <= 1e-9:
                break
            retained.append(
                (
                    gpu_id,
                    WorkloadInstance(
                        workload=inst.workload,
                        profile=inst.profile,
                        start=inst.start,
                        end=inst.end,
                        batch=inst.batch,
                        mu=inst.mu,
                    ),
                )
            )
            remaining -= float(inst.mu)

    return retained, {
        "current_instances": current_instances,
        "feasible_current_instances": feasible_current_instances,
    }


def _builders_with_retained(
    *,
    source_alloc: AllocationResult,
    retained: list[RetainedPlacement],
) -> dict[int, _GpuBuilder]:
    retained_counts = Counter(_placement_key_for_instance(gpu_id, inst) for gpu_id, inst in retained)
    retained_instances_by_key: dict[PlacementKey, list[WorkloadInstance]] = {}
    for gpu_id, inst in retained:
        retained_instances_by_key.setdefault(_placement_key_for_instance(gpu_id, inst), []).append(inst)
    builders = {gpu.gpu_id: _GpuBuilder(gpu_id=gpu.gpu_id) for gpu in source_alloc.gpus}
    for gpu in source_alloc.gpus:
        builder = builders[gpu.gpu_id]
        for inst in gpu.instances:
            key = _placement_key_for_instance(gpu.gpu_id, inst)
            if retained_counts[key] <= 0:
                continue
            builder.instances.append(retained_instances_by_key[key].pop())
            retained_counts[key] -= 1
    return builders


def _placement_key_for_instance(gpu_id: int, inst: WorkloadInstance) -> PlacementKey:
    return (int(gpu_id), int(inst.start), int(inst.end), str(inst.profile), str(inst.workload))


def _place_residual_instances(
    *,
    builders: dict[int, _GpuBuilder],
    residual_instances: list[WorkloadInstance],
    source_gpu_ids: set[int],
) -> int:
    next_gpu_id = (max(source_gpu_ids) + 1) if source_gpu_ids else 0
    placed = 0
    for inst in sorted(residual_instances, key=lambda item: (-item.size, item.workload, item.profile)):
        target = _best_existing_builder_for(builders, inst)
        if target is None:
            empty_builder = _first_empty_source_builder(builders)
            if empty_builder is None:
                while next_gpu_id in builders:
                    next_gpu_id += 1
                empty_builder = _GpuBuilder(gpu_id=next_gpu_id)
                builders[next_gpu_id] = empty_builder
                next_gpu_id += 1
            target = empty_builder
        slot = _find_legal_slot(target, inst.profile)
        if slot is None:
            continue
        target.instances.append(
            WorkloadInstance(
                workload=inst.workload,
                profile=inst.profile,
                start=slot[0],
                end=slot[1],
                batch=inst.batch,
                mu=inst.mu,
            )
        )
        placed += 1
    return placed


def _first_empty_source_builder(builders: dict[int, _GpuBuilder]) -> _GpuBuilder | None:
    for builder in sorted(builders.values(), key=lambda item: item.gpu_id):
        if not builder.instances:
            return builder
    return None


def _best_existing_builder_for(
    builders: dict[int, _GpuBuilder],
    inst: WorkloadInstance,
) -> _GpuBuilder | None:
    candidates = []
    for builder in builders.values():
        if not builder.instances:
            continue
        slot = _find_legal_slot(builder, inst.profile)
        if slot is None:
            continue
        remaining = 7 - (builder.used_slices + PROFILE_SIZE[inst.profile])
        candidates.append((remaining, builder.gpu_id, builder))
    if not candidates:
        return None
    return min(candidates, key=lambda item: (item[0], item[1]))[2]


def _find_legal_slot(builder: _GpuBuilder, profile: str) -> SlotKey | None:
    occupied = frozenset((inst.start, inst.end, inst.profile) for inst in builder.instances)
    best: tuple[int, int, int, str] | None = None
    for pattern in LEGAL_SLOT_PATTERNS:
        for slot in pattern:
            candidate = (slot.start, slot.end, slot.profile)
            if slot.profile != profile or candidate in occupied:
                continue
            combined = frozenset((*occupied, candidate))
            if combined not in LEGAL_PATTERN_KEYS:
                continue
            remaining = 7 - sum(end - start for start, end, _ in combined)
            rank = (remaining, slot.start, slot.end, slot.profile)
            if best is None or rank < best:
                best = rank
    if best is None:
        return None
    _, start, end, selected_profile = best
    return (start, end, selected_profile)

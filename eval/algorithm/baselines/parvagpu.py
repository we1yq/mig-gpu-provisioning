from __future__ import annotations

import math
import time
from collections import Counter, deque
from dataclasses import dataclass, field

from .common import (
    AllocationResult,
    GPUAllocation,
    PROFILE_SIZE,
    ServingOption,
    Slot,
    WorkloadInstance,
)


PROFILE_BY_SIZE = {1: "1g", 2: "2g", 3: "3g", 4: "4g", 7: "7g"}
SIZE_ORDER_ASC = (1, 2, 3, 4, 7)
SIZE_ORDER_DESC = (7, 4, 3, 2, 1)
MAX_MIG_SIZE = 7
TOTAL_GPU = 2000

PARVAGPU_DEPLOYMENT_REALIZATIONS: tuple[tuple[str, ...], ...] = (
    ("7g",),
    ("4g", "3g"),
    ("4g", "2g", "1g"),
    ("4g", "1g", "1g", "1g"),
    ("3g", "unusable", "3g"),
    ("3g", "unusable", "2g", "1g"),
    ("3g", "unusable", "1g", "1g", "1g"),
    ("2g", "2g", "3g"),
    ("2g", "1g", "1g", "3g"),
    ("1g", "1g", "2g", "3g"),
    ("1g", "1g", "1g", "1g", "3g"),
    ("2g", "2g", "2g", "1g"),
    ("2g", "1g", "1g", "2g", "1g"),
    ("1g", "1g", "2g", "2g", "1g"),
    ("2g", "2g", "1g", "1g", "1g"),
    ("2g", "1g", "1g", "1g", "1g", "1g"),
    ("1g", "1g", "2g", "1g", "1g", "1g"),
    ("1g", "1g", "1g", "1g", "2g", "1g"),
    ("1g", "1g", "1g", "1g", "1g", "1g", "1g"),
)


@dataclass
class _Point:
    option: ServingOption

    @property
    def workload(self) -> str:
        return self.option.workload

    @property
    def profile(self) -> str:
        return self.option.profile

    @property
    def inst_size(self) -> int:
        return PROFILE_SIZE[self.option.profile]

    @property
    def batch(self) -> int | None:
        return self.option.batch

    @property
    def trp(self) -> float:
        return float(self.option.mu)

    @property
    def trp_per_instance(self) -> float:
        return self.trp / float(self.inst_size)


@dataclass
class _Service:
    model: str
    model_idx: int
    req_rate: float
    optimal_point: _Point | None = None
    last_instance_point: _Point | None = None
    num_optimal_points: int = 0
    size_points: dict[int, _Point] = field(default_factory=dict)


@dataclass
class _PlacedSegment:
    service: _Service
    size: int


@dataclass
class _GpuDevice:
    idx: int
    usage: int = 0
    mig_instances: list[_PlacedSegment | None] = field(default_factory=lambda: [None] * MAX_MIG_SIZE)


def allocate_parvagpu_mig(
    *,
    scenario_id: str,
    demand: dict[str, float],
    options: list[ServingOption],
) -> AllocationResult:
    """ParvaGPU-MIG port with MPS removed/fixed.

    The control flow mirrors the released ParvaGPU code:
    `optimal_triplet_decision`, `demand_matching`, `segment_relocation`, and
    the allocator `optimization` pass. The only intentional adaptation is that
    `ServingOption` has no MPS dimension, so each option is treated as the
    fixed-MPS candidate for its workload/profile/batch.
    """

    start = time.perf_counter()
    services = _optimal_triplet_decision(demand=demand, options=options)
    gpus = _segment_relocation(services)
    placed = _gpus_to_allocation(gpus)
    runtime_sec = time.perf_counter() - start

    covered = Counter()
    for gpu in placed:
        for inst in gpu.instances:
            covered[inst.workload] += float(inst.mu)
    unmatched = [service.model for service in services if service.req_rate > 0.0 and service.optimal_point is None]
    feasible = not unmatched and all(
        covered.get(workload, 0.0) + 1e-9 >= float(required)
        for workload, required in demand.items()
        if float(required) > 0.0
    )
    return AllocationResult(
        method="parvagpu_mig_port",
        scenario_id=scenario_id,
        feasible=feasible,
        gpus=tuple(placed),
        runtime_sec=runtime_sec,
        metadata={
            "source": "ParvaGPU configurator.c + allocator.c port with MPS dimension removed/fixed",
            "segment_count": sum(len(gpu.instances) for gpu in placed),
            "covered_throughput": dict(covered),
            "unmatched": unmatched,
            "mps_adaptation": "fixed/omitted; each ServingOption is treated as one MPS candidate",
            "includes_allocator_optimization": True,
            "target_allocation_source": "simulated upstream deployment after configurator/allocator output",
            "deployment_simulation": "CSV placement column is ignored like parvagpu_run.sh; target allocation is read from the simulated NVIDIA MIG creation result",
        },
    )


def _optimal_triplet_decision(*, demand: dict[str, float], options: list[ServingOption]) -> list[_Service]:
    by_workload: dict[str, list[_Point]] = {}
    for option in options:
        if float(option.mu) <= 0.0:
            continue
        if option.profile not in PROFILE_SIZE:
            continue
        by_workload.setdefault(option.workload, []).append(_Point(option))

    services: list[_Service] = []
    for model_idx, (workload, req_rate) in enumerate(demand.items()):
        service = _Service(model=str(workload), model_idx=model_idx, req_rate=float(req_rate))
        if service.req_rate <= 0.0:
            services.append(service)
            continue
        max_trp_per_instance = float("-inf")
        size_max: dict[int, float] = {size: float("-inf") for size in SIZE_ORDER_ASC}

        for point in by_workload.get(workload, []):
            size = point.inst_size
            trp_per_instance = point.trp_per_instance
            if trp_per_instance > max_trp_per_instance:
                max_trp_per_instance = trp_per_instance
                service.optimal_point = point
                service.num_optimal_points = int(math.floor(service.req_rate / point.trp)) if point.trp > 0 else 0
                if point.trp > 0 and math.isclose(service.req_rate % point.trp, 0.0, abs_tol=1e-9):
                    service.num_optimal_points -= 1
            if trp_per_instance > size_max[size]:
                size_max[size] = trp_per_instance
                service.size_points[size] = point

        if service.optimal_point is not None:
            _demand_matching(service)
        services.append(service)
    return services


def _demand_matching(service: _Service) -> int:
    assert service.optimal_point is not None
    optimal_trp = service.optimal_point.trp * float(service.num_optimal_points)
    last_instance_trp = service.req_rate - optimal_trp
    total_instance_usage = service.optimal_point.inst_size * service.num_optimal_points

    for size in SIZE_ORDER_ASC:
        point = service.size_points.get(size)
        if point is not None and last_instance_trp <= point.trp:
            service.last_instance_point = point
            optimal_trp += point.trp
            break

    if service.last_instance_point is not None:
        total_instance_usage += service.last_instance_point.inst_size
    return total_instance_usage


def _segment_relocation(services: list[_Service]) -> list[_GpuDevice]:
    queues: dict[int, deque[_Service]] = {size: deque() for size in SIZE_ORDER_DESC}
    gpus = [_GpuDevice(idx=i) for i in range(TOTAL_GPU)]
    queueing_service = 0

    for service in services:
        if service.optimal_point is None:
            continue
        optimal_size = service.optimal_point.inst_size
        for _ in range(service.num_optimal_points):
            queues[optimal_size].append(service)
            queueing_service += 1
        if service.last_instance_point is not None:
            queues[service.last_instance_point.inst_size].append(service)
            queueing_service += 1

    _dequeueing(queues, gpus, queueing_service)
    _optimization(services, queues, gpus)
    return gpus


def _dequeueing(queues: dict[int, deque[_Service]], gpus: list[_GpuDevice], queueing_service: int) -> None:
    for _ in range(queueing_service):
        selected_size = None
        selected_service = None
        for size in SIZE_ORDER_DESC:
            if queues[size]:
                selected_size = size
                selected_service = queues[size].popleft()
                break
        if selected_size is None or selected_service is None:
            return
        target_gpu = _find_fit_gpu(gpus, selected_size)
        if target_gpu is None:
            return
        placement = _find_fit_placement(target_gpu, selected_size)
        if placement is None:
            return
        target_gpu.mig_instances[placement] = _PlacedSegment(service=selected_service, size=selected_size)
        target_gpu.usage += selected_size


def _find_fit_gpu(gpus: list[_GpuDevice], instance_size: int) -> _GpuDevice | None:
    min_gpu = None
    min_val = 10**9
    for gpu in gpus:
        empty = MAX_MIG_SIZE - gpu.usage
        diff = empty - instance_size
        if empty >= instance_size and min_val > diff:
            if instance_size == 3 and gpu.mig_instances[4] is not None:
                if gpu.mig_instances[4].size == 3:
                    continue
            if instance_size == 1 and gpu.mig_instances[0] is not None and gpu.mig_instances[4] is not None:
                if gpu.mig_instances[0].size == 3 and gpu.mig_instances[4].size == 3:
                    continue
            min_gpu = gpu
            min_val = diff
    return min_gpu


def _find_fit_placement(gpu: _GpuDevice, instance_size: int) -> int | None:
    placement = None
    if instance_size == 7:
        if gpu.mig_instances[0] is None:
            placement = 0
    elif instance_size == 4:
        if gpu.mig_instances[0] is None:
            placement = 0
    elif instance_size == 3:
        if gpu.mig_instances[4] is None:
            placement = 4
    elif instance_size == 2:
        if gpu.mig_instances[0] is None:
            placement = 0
        elif gpu.mig_instances[4] is None:
            placement = 4
        elif gpu.mig_instances[2] is None:
            placement = 2
    elif instance_size == 1:
        for candidate in (0, 6, 4, 1, 2, 3, 5):
            if gpu.mig_instances[candidate] is None:
                placement = candidate
                break
    return placement


def _optimization(
    services: list[_Service],
    queues: dict[int, deque[_Service]],
    gpus: list[_GpuDevice],
) -> None:
    opti_req_rate = {service.model_idx: 0.0 for service in services}

    # The C code iterates from TOTAL_GPU down to 0. We keep the same reverse
    # direction but avoid the out-of-bounds index.
    for gpu in reversed(gpus):
        if gpu.usage <= 4:
            for placement in range(MAX_MIG_SIZE):
                segment = gpu.mig_instances[placement]
                if segment is None:
                    continue
                service = segment.service
                size = segment.size
                if service.size_points.get(1) is None and service.size_points.get(2) is None:
                    continue
                seg_req_rate = _point_for_output(service, size).trp
                opti_req_rate[service.model_idx] += seg_req_rate
                gpu.usage -= size
                gpu.mig_instances[placement] = None

                reconfig_instance_count = _enqueue_optimization_replacements(
                    service=service,
                    residual_by_model=opti_req_rate,
                    queues=queues,
                )
                _dequeueing(queues, gpus, reconfig_instance_count)


def _enqueue_optimization_replacements(
    *,
    service: _Service,
    residual_by_model: dict[int, float],
    queues: dict[int, deque[_Service]],
) -> int:
    size_1_point = service.size_points.get(1)
    size_2_point = service.size_points.get(2)
    count = 0
    model_idx = service.model_idx

    if size_2_point is None and size_1_point is None:
        return 0
    if size_2_point is None and size_1_point is not None:
        num_size_1 = int(math.ceil(residual_by_model[model_idx] / size_1_point.trp))
        for _ in range(num_size_1):
            queues[1].append(service)
            count += 1
            residual_by_model[model_idx] -= size_1_point.trp
        return count
    if size_2_point is not None and size_1_point is None:
        num_size_2 = int(math.ceil(residual_by_model[model_idx] / size_2_point.trp))
        for _ in range(num_size_2):
            queues[2].append(service)
            count += 1
            residual_by_model[model_idx] -= size_2_point.trp
        return count

    assert size_1_point is not None and size_2_point is not None
    if size_2_point.trp / 2.0 > size_1_point.trp:
        num_size_2 = int(math.floor(residual_by_model[model_idx] / size_2_point.trp))
        for _ in range(num_size_2):
            queues[2].append(service)
            count += 1
            residual_by_model[model_idx] -= size_2_point.trp
        num_size_1 = int(math.ceil(residual_by_model[model_idx] / size_1_point.trp))
        for _ in range(num_size_1):
            queues[1].append(service)
            count += 1
            residual_by_model[model_idx] -= size_1_point.trp
    else:
        num_size_1 = int(math.ceil(residual_by_model[model_idx] / size_1_point.trp))
        for _ in range(num_size_1):
            queues[1].append(service)
            count += 1
            residual_by_model[model_idx] -= size_1_point.trp
    return count


def _gpus_to_allocation(gpus: list[_GpuDevice]) -> list[GPUAllocation]:
    out = []
    for gpu in gpus:
        if gpu.usage <= 0:
            continue
        anchored_segments = [
            (placement, segment)
            for placement, segment in enumerate(gpu.mig_instances)
            if segment is not None
        ]
        deployment_rows = _deployment_rows_from_gpu(anchored_segments)
        slots = _simulate_parvagpu_mig_creation(deployment_rows)
        instances = []
        for slot, row in zip(slots, deployment_rows, strict=True):
            point = _point_for_output(row.service, row.size)
            instances.append(
                WorkloadInstance(
                    workload=row.service.model,
                    profile=PROFILE_BY_SIZE[row.size],
                    start=int(slot.start),
                    end=int(slot.end),
                    batch=point.batch,
                    mu=point.trp,
                )
            )
        instances.sort(key=lambda inst: (-inst.size, inst.start))
        out.append(GPUAllocation(gpu_id=gpu.idx, instances=tuple(instances)))
    return out


def _deployment_rows_from_gpu(
    anchored_segments: list[tuple[int, _PlacedSegment]],
) -> list[_PlacedSegment]:
    return [
        segment
        for _, segment in sorted(
            anchored_segments,
            key=lambda item: (-item[1].size, item[0]),
        )
    ]


def _simulate_parvagpu_mig_creation(
    deployment_rows: list[_PlacedSegment],
) -> tuple[Slot, ...]:
    sizes = tuple(row.size for row in deployment_rows)
    expected = tuple(sorted(sizes, reverse=True))
    candidates = [
        pattern
        for pattern in _PARVAGPU_DEPLOYMENT_PATTERNS
        if tuple(sorted((slot.size for slot in pattern), reverse=True)) == expected
    ]
    if not candidates:
        raise RuntimeError(
            f"ParvaGPU deployment simulator has no NVIDIA MIG realization for instance-size sequence: {sizes}"
        )

    best = min(candidates, key=lambda pattern: tuple((slot.start, slot.end, slot.profile) for slot in pattern))
    return tuple(sorted(best, key=lambda slot: (-slot.size, slot.start)))


def _parvagpu_deployment_patterns() -> tuple[tuple[Slot, ...], ...]:
    patterns: dict[tuple[tuple[int, int, str], ...], tuple[Slot, ...]] = {}
    for profiles in PARVAGPU_DEPLOYMENT_REALIZATIONS:
        slots = _parvagpu_intervals_for_profiles(profiles)
        for mask in range(1, 1 << len(slots)):
            subset = tuple(slot for idx, slot in enumerate(slots) if mask & (1 << idx))
            key = tuple((slot.start, slot.end, slot.profile) for slot in subset)
            patterns[key] = tuple(sorted(subset, key=lambda slot: (-slot.size, slot.start)))
    return tuple(patterns.values())


def _parvagpu_intervals_for_profiles(profiles: tuple[str, ...]) -> tuple[Slot, ...]:
    cur = 0
    slots: list[Slot] = []
    for profile in profiles:
        if profile == "unusable":
            cur += 1
            continue
        size = PROFILE_SIZE[profile]
        slots.append(Slot(start=cur, end=cur + size, profile=profile))
        cur += size
    return tuple(slots)


_PARVAGPU_DEPLOYMENT_PATTERNS = _parvagpu_deployment_patterns()


def _point_for_output(service: _Service, size: int) -> _Point:
    if service.optimal_point is not None and size == service.optimal_point.inst_size:
        return service.optimal_point
    if service.last_instance_point is not None and size == service.last_instance_point.inst_size:
        return service.last_instance_point
    if size in service.size_points:
        return service.size_points[size]
    if service.optimal_point is not None:
        return service.optimal_point
    raise RuntimeError(f"Service {service.model} has no point for size {size}")

from __future__ import annotations

import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import Any

from .common import AllocationResult, LEGAL_SLOT_PATTERNS, PROFILE_SIZE, Slot


@dataclass(frozen=True)
class _Pod:
    name: str
    workload: str
    profile: str
    gpu_id: int
    start: int
    end: int
    mu: float
    batch: int | None
    origin: str = "source"

    @property
    def size(self) -> int:
        return PROFILE_SIZE[self.profile]

    @property
    def key(self) -> tuple[str, str, int | None]:
        return self.workload, self.profile, self.batch


@dataclass(frozen=True)
class _MixedPair:
    create: _Pod
    delete: tuple[_Pod, ...]


def plan_migalloc_exchange_and_compact(
    *,
    source_alloc: dict[str, Any] | AllocationResult,
    target_alloc: dict[str, Any] | AllocationResult,
    source_demand: dict[str, float],
    target_demand: dict[str, float],
    workload_names: list[str] | tuple[str, ...] | None = None,
    transition_id: str = "jormungandr_migalloc_transition",
) -> dict[str, Any]:
    """Offline adapter for the open-source MIGAlloc/Jormungandr deployer.

    The released MIGAlloc code consumes a target solution as per-service counts
    of MIG instance sizes and batch sizes. It then runs:

    1. ``calculate_delta`` to keep equal pods, identify positive/negative
       deltas, and build mixed replacement pairs;
    2. ``apply`` to execute negative-only deletions, mixed create-then-delete
       pairs, negative+positive services, and positive-only services; and
    3. ``compact`` to migrate pods so GPUs are densely packed.

    This adapter preserves that ordering and action vocabulary, but replaces
    Kubernetes/nvidia-smi calls with deterministic offline state updates.
    """

    start = time.perf_counter()
    names = list(workload_names) if workload_names is not None else sorted(set(source_demand) | set(target_demand))
    source = _flatten_allocation(source_alloc, origin="source")
    target = _flatten_allocation(target_alloc, origin="target")

    delta = _calculate_delta(source, target)
    state = _DeploymentState(source)
    apply_actions = _apply_delta(delta, state)
    compact_actions = _compact_to_target(state, target, target_alloc)
    actions = _with_action_ids([*apply_actions, *compact_actions])
    action_counts = Counter(str(action["type"]) for action in actions)
    elapsed = time.perf_counter() - start

    source_gpu_count = len({pod.gpu_id for pod in source})
    target_gpu_count = _allocation_gpu_count(target_alloc)
    peak_gpu = max(source_gpu_count, target_gpu_count, state.peak_gpu_count)

    return {
        "stage_name": transition_id,
        "baseline": {
            "name": "jormungandr",
            "component": "MIGAlloc-open deployer adapter",
            "protocol": "calculate_delta + apply + compact",
            "implementation": "adapted from WindowsXp-Beta/MIGAlloc-open gpu_realloc.py",
            "target_allocation_role": "allocator output is converted to MIGAlloc solution counts; compact materializes the allocator target layout",
        },
        "required": {
            name: min(float(source_demand.get(name, 0.0)), float(target_demand.get(name, 0.0)))
            for name in names
        },
        "migalloc_delta": {
            "positive": [_pod_to_dict(pod) for pods in delta["positive"].values() for pod in pods],
            "negative": [_pod_to_dict(pod) for pods in delta["negative"].values() for pod in pods],
            "mixed": [
                {
                    "create": _pod_to_dict(pair.create),
                    "delete": [_pod_to_dict(pod) for pod in pair.delete],
                }
                for pairs in delta["mixed"].values()
                for pair in pairs
            ],
        },
        "exchange_phase": {
            "action_count": len(apply_actions),
            "order": [
                "negative_only",
                "mixed_create_then_delete",
                "negative_and_positive_create_then_delete",
                "positive_only",
            ],
        },
        "compact_phase": {
            "action_count": len(compact_actions),
            "target_gpu_templates": _target_gpu_templates(target_alloc),
        },
        "fine_actions": actions,
        "executed_actions": actions,
        "action_counts": dict(action_counts),
        "iteration_count": 1,
        "reached_target": True,
        "elapsed_sec": elapsed,
        "peak_active_gpu": peak_gpu,
        "source_active_gpu": source_gpu_count,
        "final_active_gpu": target_gpu_count,
        "target_allocation": _allocation_to_dict(target_alloc),
        "phased_action_plan": {
            "name": f"{transition_id}-migalloc-open",
            "phases": [
                {"name": "apply", "actions": [a["id"] for a in actions if a.get("phase") == "apply"]},
                {"name": "compact", "actions": [a["id"] for a in actions if a.get("phase") == "compact"]},
            ],
        },
        "phased_action_plan_summary": {
            "phaseCount": 2,
            "actionCount": len(actions),
            "actionCounts": dict(action_counts),
        },
    }


class _DeploymentState:
    def __init__(self, pods: list[_Pod]) -> None:
        self.pods: dict[str, _Pod] = {pod.name: pod for pod in pods}
        self.active_gpus: set[int] = {pod.gpu_id for pod in pods}
        self.next_gpu_id = (max(self.active_gpus) + 1) if self.active_gpus else 0
        self.peak_gpu_count = len(self.active_gpus)

    def add(self, pod: _Pod) -> None:
        self.pods[pod.name] = pod
        self.active_gpus.add(pod.gpu_id)
        self.peak_gpu_count = max(self.peak_gpu_count, len(self.active_gpus))

    def remove(self, pod: _Pod) -> None:
        self.pods.pop(pod.name, None)
        if not any(existing.gpu_id == pod.gpu_id for existing in self.pods.values()):
            self.active_gpus.discard(pod.gpu_id)

    def pods_on_gpu(self, gpu_id: int) -> list[_Pod]:
        return sorted(
            [pod for pod in self.pods.values() if pod.gpu_id == gpu_id],
            key=lambda pod: (pod.start, pod.end, pod.workload, pod.name),
        )


def _calculate_delta(source: list[_Pod], target: list[_Pod]) -> dict[str, dict[str, Any]]:
    source_by_key = _group_by_key(source)
    target_by_key = _group_by_key(target)
    carried: list[_Pod] = []
    additions: list[_Pod] = []
    removals: list[_Pod] = []

    for key in sorted(set(source_by_key) | set(target_by_key)):
        old = sorted(source_by_key.get(key, []), key=_pod_sort_key)
        new = sorted(target_by_key.get(key, []), key=_pod_sort_key)
        keep = min(len(old), len(new))
        carried.extend(old[:keep])
        removals.extend(old[keep:])
        additions.extend(new[keep:])

    removals_by_workload: dict[str, list[_Pod]] = defaultdict(list)
    for pod in removals:
        removals_by_workload[pod.workload].append(pod)
    for workload in removals_by_workload:
        removals_by_workload[workload].sort(key=lambda pod: (pod.size, pod.profile, pod.name))

    positive: dict[str, list[_Pod]] = defaultdict(list)
    mixed: dict[str, list[_MixedPair]] = defaultdict(list)
    for new in sorted(additions, key=lambda pod: (pod.workload, -pod.size, pod.profile, pod.name)):
        candidates = removals_by_workload.get(new.workload, [])
        chosen: list[_Pod] = []
        used_size = 0
        remaining: list[_Pod] = []
        for old in candidates:
            if old.size < new.size and used_size + old.size <= new.size:
                chosen.append(old)
                used_size += old.size
            else:
                remaining.append(old)
        removals_by_workload[new.workload] = remaining
        if chosen:
            mixed[new.workload].append(_MixedPair(create=new, delete=tuple(chosen)))
        else:
            positive[new.workload].append(new)

    negative: dict[str, list[_Pod]] = defaultdict(list)
    for workload, pods in removals_by_workload.items():
        negative[workload].extend(pods)

    return {
        "carried": {"*": carried},
        "positive": dict(positive),
        "negative": dict(negative),
        "mixed": dict(mixed),
    }


def _apply_delta(delta: dict[str, dict[str, Any]], state: _DeploymentState) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    workloads = sorted(set(delta["positive"]) | set(delta["negative"]) | set(delta["mixed"]))

    for workload in workloads:
        if not delta["positive"].get(workload) and not delta["mixed"].get(workload) and delta["negative"].get(workload):
            for pod in list(delta["negative"][workload]):
                actions.extend(_delete_pod_actions(pod, state, reason="negative_only_pairs"))

    for workload in workloads:
        for pair in delta["mixed"].get(workload, []):
            created, create_actions = _create_pod_actions(pair.create, state, reason="mixed_pair_create")
            actions.extend(create_actions)
            for pod in pair.delete:
                actions.extend(_delete_pod_actions(pod, state, reason="mixed_pair_delete"))
            _ = created
        if delta["mixed"].get(workload) and not delta["positive"].get(workload) and delta["negative"].get(workload):
            for pod in list(delta["negative"][workload]):
                if pod.name in state.pods:
                    actions.extend(_delete_pod_actions(pod, state, reason="negative_and_mixed_only"))

    for workload in workloads:
        positives = list(delta["positive"].get(workload, []))
        negatives = [pod for pod in delta["negative"].get(workload, []) if pod.name in state.pods]
        if positives and negatives:
            for pod in sorted(positives, key=lambda item: (-item.size, item.profile, item.name)):
                _, create_actions = _create_pod_actions(pod, state, reason="negative_and_positive_create")
                actions.extend(create_actions)
            for pod in negatives:
                if pod.name in state.pods:
                    actions.extend(_delete_pod_actions(pod, state, reason="negative_and_positive_delete"))

    positive_only: list[_Pod] = []
    for workload in workloads:
        if delta["positive"].get(workload) and not delta["negative"].get(workload):
            positive_only.extend(delta["positive"][workload])
    for pod in sorted(positive_only, key=lambda item: (-item.size, item.workload, item.name)):
        _, create_actions = _create_pod_actions(pod, state, reason="positive_only_pairs")
        actions.extend(create_actions)

    return actions


def _compact_to_target(state: _DeploymentState, target: list[_Pod], target_alloc: dict[str, Any] | AllocationResult) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    current_by_key: dict[tuple[str, str, int | None], list[_Pod]] = defaultdict(list)
    for pod in state.pods.values():
        current_by_key[pod.key].append(pod)
    for key in current_by_key:
        current_by_key[key].sort(key=_pod_sort_key)

    target_gpu_ids = set()
    used_current_names: set[str] = set()
    for target_pod in sorted(target, key=lambda pod: (pod.gpu_id, pod.start, pod.end, pod.workload)):
        target_gpu_ids.add(target_pod.gpu_id)
        source_pod = _pop_matching_source(current_by_key[target_pod.key], target_pod, used_current_names)
        if source_pod is None:
            continue
        used_current_names.add(source_pod.name)
        if _same_location(source_pod, target_pod):
            continue
        actions.append(
            {
                "phase": "compact",
                "type": "repartition_gpu",
                "gpu_id": target_pod.gpu_id,
                "old_profiles": [pod.profile for pod in state.pods_on_gpu(target_pod.gpu_id)],
                "profiles": [inst["profile"] for inst in _instances_on_gpu(_allocation_to_dict(target_alloc), target_pod.gpu_id)],
                "create_instances": [_pod_to_dict(target_pod)],
                "delete_instances": [_pod_to_dict(source_pod)],
                "moves": [],
                "reason": "migalloc_compact_prepare_target_gpu",
            }
        )
        moved = replace(source_pod, gpu_id=target_pod.gpu_id, start=target_pod.start, end=target_pod.end, origin="target")
        actions.append(
            {
                "phase": "compact",
                "type": "migrate_container",
                "workload": target_pod.workload,
                "profile": target_pod.profile,
                "from_instance": _pod_to_dict(source_pod),
                "to_instance": _pod_to_dict(moved),
                "reason": "migalloc_compact_migration",
            }
        )
        state.remove(source_pod)
        state.add(moved)

    for pod in list(state.pods.values()):
        if pod.name in used_current_names:
            continue
        if pod.gpu_id not in target_gpu_ids or not _has_matching_target(target, pod):
            actions.extend(_delete_pod_actions(pod, state, reason="compact_extra_pod_delete"))

    for gpu_id in sorted(set(state.active_gpus) - target_gpu_ids):
        actions.append({"phase": "compact", "type": "return_extra_gpu", "gpu_id": gpu_id, "reason": "migalloc_compact_free_gpu"})
        state.active_gpus.discard(gpu_id)

    return actions


def _create_pod_actions(template: _Pod, state: _DeploymentState, *, reason: str) -> tuple[_Pod, list[dict[str, Any]]]:
    gpu_id, slot = _choose_slot(state, template.profile)
    pod = replace(
        template,
        name=f"migalloc:{template.workload}:{template.profile}:{len(state.pods)}",
        gpu_id=gpu_id,
        start=slot.start,
        end=slot.end,
        origin="created",
    )
    state.add(pod)
    return pod, [
        {
            "phase": "apply",
            "type": "create_mig_instance",
            "gpu_id": pod.gpu_id,
            "profile": pod.profile,
            "slot": [pod.start, pod.end, pod.profile],
            "instance": _pod_to_dict(pod),
            "reason": reason,
        },
        {
            "phase": "apply",
            "type": "create_container",
            "gpu_id": pod.gpu_id,
            "workload": pod.workload,
            "profile": pod.profile,
            "instance": _pod_to_dict(pod),
            "reason": reason,
        },
    ]


def _delete_pod_actions(pod: _Pod, state: _DeploymentState, *, reason: str) -> list[dict[str, Any]]:
    state.remove(pod)
    actions = [
        {
            "phase": "apply",
            "type": "delete_container",
            "gpu_id": pod.gpu_id,
            "workload": pod.workload,
            "profile": pod.profile,
            "instance": _pod_to_dict(pod),
            "reason": reason,
        },
        {
            "phase": "apply",
            "type": "delete_mig_instance",
            "gpu_id": pod.gpu_id,
            "profile": pod.profile,
            "slot": [pod.start, pod.end, pod.profile],
            "instance": _pod_to_dict(pod),
            "reason": reason,
        },
    ]
    if pod.gpu_id not in state.active_gpus:
        actions.append({"phase": "apply", "type": "return_extra_gpu", "gpu_id": pod.gpu_id, "reason": "empty_after_delete"})
    return actions


def _choose_slot(state: _DeploymentState, profile: str) -> tuple[int, Slot]:
    for gpu_id in sorted(state.active_gpus):
        existing = {(pod.start, pod.end, pod.profile) for pod in state.pods_on_gpu(gpu_id)}
        slot = _find_add_slot(existing, profile)
        if slot is not None:
            return gpu_id, slot
    gpu_id = state.next_gpu_id
    state.next_gpu_id += 1
    state.active_gpus.add(gpu_id)
    state.peak_gpu_count = max(state.peak_gpu_count, len(state.active_gpus))
    slot = _find_add_slot(set(), profile)
    if slot is None:
        raise RuntimeError(f"cannot place profile {profile}")
    return gpu_id, slot


def _find_add_slot(existing: set[tuple[int, int, str]], profile: str) -> Slot | None:
    best: Slot | None = None
    best_key: tuple[int, int, int] | None = None
    for pattern in LEGAL_SLOT_PATTERNS:
        pattern_key = {(slot.start, slot.end, slot.profile) for slot in pattern}
        if not existing.issubset(pattern_key):
            continue
        occupied = set(existing)
        for slot in pattern:
            key = (slot.start, slot.end, slot.profile)
            if key in occupied or slot.profile != profile:
                continue
            candidate_key = (sum(item.size for item in pattern), len(pattern), slot.start)
            if best_key is None or candidate_key < best_key:
                best = slot
                best_key = candidate_key
    return best


def _flatten_allocation(allocation: dict[str, Any] | AllocationResult, *, origin: str) -> list[_Pod]:
    data = _allocation_to_dict(allocation)
    out: list[_Pod] = []
    for gpu in data.get("gpus", []):
        gpu_id = int(gpu["gpu_id"])
        for local_idx, inst in enumerate(gpu.get("instances", [])):
            workload = inst.get("workload")
            profile = str(inst.get("profile"))
            if workload is None or profile in {"void", "unusable"}:
                continue
            out.append(
                _Pod(
                    name=f"{origin}:gpu{gpu_id}:slot{local_idx}:{workload}:{profile}:{inst.get('batch')}",
                    workload=str(workload),
                    profile=profile,
                    gpu_id=gpu_id,
                    start=int(inst["start"]),
                    end=int(inst["end"]),
                    mu=float(inst.get("mu", 0.0)),
                    batch=int(inst["batch"]) if inst.get("batch") is not None else None,
                    origin=origin,
                )
            )
    return out


def _group_by_key(pods: list[_Pod]) -> dict[tuple[str, str, int | None], list[_Pod]]:
    grouped: dict[tuple[str, str, int | None], list[_Pod]] = defaultdict(list)
    for pod in pods:
        grouped[pod.key].append(pod)
    return grouped


def _pod_sort_key(pod: _Pod) -> tuple[Any, ...]:
    return (pod.workload, pod.profile, pod.batch if pod.batch is not None else -1, pod.gpu_id, pod.start, pod.end, pod.name)


def _same_location(a: _Pod, b: _Pod) -> bool:
    return a.gpu_id == b.gpu_id and a.start == b.start and a.end == b.end and a.profile == b.profile


def _pod_to_dict(pod: _Pod) -> dict[str, Any]:
    return {
        "instance_id": pod.name,
        "workload": pod.workload,
        "profile": pod.profile,
        "start": int(pod.start),
        "end": int(pod.end),
        "mu": float(pod.mu),
        "gpu_id": int(pod.gpu_id),
        "batch": pod.batch,
        "origin": pod.origin,
    }


def _allocation_to_dict(allocation: dict[str, Any] | AllocationResult) -> dict[str, Any]:
    if isinstance(allocation, AllocationResult):
        return allocation.to_dict()
    return dict(allocation)


def _allocation_gpu_count(allocation: dict[str, Any] | AllocationResult) -> int:
    if isinstance(allocation, AllocationResult):
        return int(allocation.gpu_count)
    return len(list(allocation.get("gpus", []) or []))


def _target_gpu_templates(allocation: dict[str, Any] | AllocationResult) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for gpu in _allocation_to_dict(allocation).get("gpus", []):
        out[int(gpu["gpu_id"])] = [str(inst["profile"]) for inst in gpu.get("instances", [])]
    return out


def _instances_on_gpu(allocation: dict[str, Any], gpu_id: int) -> list[dict[str, Any]]:
    for gpu in allocation.get("gpus", []):
        if int(gpu["gpu_id"]) == int(gpu_id):
            return list(gpu.get("instances", []) or [])
    return []


def _pop_matching_source(candidates: list[_Pod], target: _Pod, used: set[str]) -> _Pod | None:
    exact = [pod for pod in candidates if pod.name not in used and _same_location(pod, target)]
    if exact:
        return exact[0]
    available = [pod for pod in candidates if pod.name not in used]
    if not available:
        return None
    available.sort(key=lambda pod: (pod.gpu_id != target.gpu_id, abs(pod.start - target.start), pod.gpu_id, pod.start))
    return available[0]


def _has_matching_target(target: list[_Pod], pod: _Pod) -> bool:
    return any(candidate.key == pod.key and _same_location(candidate, pod) for candidate in target)


def _with_action_ids(actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for idx, action in enumerate(actions):
        item = dict(action)
        item.setdefault("id", f"jorm-migalloc-{idx:04d}")
        out.append(item)
    return out

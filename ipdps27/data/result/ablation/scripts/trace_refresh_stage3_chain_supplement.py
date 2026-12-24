"""Saved-plan-only DAG chain diagnostics for the 4.5 trace supplement."""
from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict, deque
from pathlib import Path

import pandas as pd
import rerun_paths as rp

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT.parents[1] / "algorithms"), str(ROOT.parents[1] / "algorithms/slicewise")]
BASE = rp.results("trace_refresh", "results/trace_refresh_20260925")
FACTORIAL = BASE / "factorial"
AUDIT = BASE / "audit/30min/plans"
OUTPUT = BASE / "factorial_chain_supplement"
REPORT = rp.reports("trace_refresh", "reports/trace_refresh_20260925") / "4.5-supplement.md"
METHODS = ("SW", "Bridge-only", "Bridge-only-Reuse", "SW-Reuse")


def longest_path(node_ids, dependencies, removed_edges=frozenset()):
    """Return unit-vertex longest path, forward/backward DP, and topological order."""
    ids = list(node_ids)
    known = set(ids)
    if len(known) != len(ids):
        raise ValueError("duplicate node IDs")
    parents = {node: set(dependencies.get(node, ())) for node in ids}
    for node, deps in parents.items():
        missing = deps - known
        if missing:
            raise ValueError(f"dangling dependencies for {node}: {sorted(missing)}")
    children = {node: set() for node in ids}
    indegree = {node: 0 for node in ids}
    for child, deps in parents.items():
        for parent in deps:
            if (parent, child) in removed_edges:
                continue
            children[parent].add(child)
            indegree[child] += 1
    ready = deque(node for node in ids if indegree[node] == 0)
    order = []
    while ready:
        node = ready.popleft()
        order.append(node)
        for child in children[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    if len(order) != len(ids):
        raise ValueError("dependency graph contains a cycle")

    forward = {}
    for node in order:
        forward[node] = 1 + max((forward[p] for p in parents[node]
                                 if (p, node) not in removed_edges), default=0)
    backward = {}
    for node in reversed(order):
        backward[node] = 1 + max((backward[c] for c in children[node]), default=0)
    length = max(forward.values(), default=0)
    longest_edges = {(parent, child)
                     for child, deps in parents.items() for parent in deps
                     if (parent, child) not in removed_edges
                     and forward[parent] + backward[child] == length}
    return dict(vertices=length, edges=max(0, length - 1), forward=forward,
                backward=backward, order=order, longest_edges=longest_edges)


def physical_reuse_edges(nodes):
    """Find direct dependency edges pairing release/acquire for the same physical ID."""
    by_id = {str(node["id"]): node for node in nodes}
    if len(by_id) != len(nodes):
        raise ValueError("duplicate node IDs")
    release_by_action_key = {}
    for node in nodes:
        action = node.get("action", {})
        effect = action.get("physicalGpuEffect", {})
        if effect.get("type") == "release":
            key = action.get("actionKey")
            if key:
                release_by_action_key[key] = node

    edges, unmatched = [], []
    for acquire in nodes:
        action = acquire.get("action", {})
        effect = action.get("physicalGpuEffect", {})
        if effect.get("type") != "acquire":
            continue
        release_key = effect.get("reuseDependencyActionKey")
        if not release_key:
            continue
        release = release_by_action_key.get(release_key)
        acquire_id = str(acquire["id"])
        acquire_deps = set(map(str, acquire.get("dependsOn", [])))
        if (release is None or str(release["id"]) not in acquire_deps
                or release.get("action", {}).get("physicalGpuEffect", {}).get("physicalGpuId")
                != effect.get("physicalGpuId")):
            unmatched.append(dict(acquire=acquire_id, release_action_key=release_key,
                                  physical_gpu_id=effect.get("physicalGpuId")))
            continue
        edges.append((str(release["id"]), acquire_id))
    return edges, unmatched


def has_alternate_path(source, target, dependencies, removed_edges):
    children = defaultdict(set)
    for child, parents in dependencies.items():
        for parent in parents:
            if (parent, child) not in removed_edges:
                children[parent].add(child)
    pending = [source]
    visited = {source}
    while pending:
        current = pending.pop()
        for child in children[current]:
            if child == target:
                return True
            if child not in visited:
                visited.add(child)
                pending.append(child)
    return False


def load_plan(case, method):
    if method == "SW":
        path = AUDIT / f"{case}_ours.pkl"
    else:
        path = FACTORIAL / "plans" / f"{case}_{method}.pkl"
    return path, pickle.loads(path.read_bytes())


def inspect_plan(case, method):
    path, plan = load_plan(case, method)
    phased = plan["phased_action_plan"]
    nodes = phased.get("nodes", [])
    if len(nodes) != len(plan.get("executed_actions", [])):
        raise ValueError(f"{case}/{method}: DAG nodes differ from primitive action count")
    ids = [str(node["id"]) for node in nodes]
    deps = {str(node["id"]): set(map(str, node.get("dependsOn", []))) for node in nodes}
    chain = longest_path(ids, deps)
    edges, unmatched = physical_reuse_edges(nodes)
    long_edges = chain["longest_edges"]
    any_longest_reuse_edge = any(edge in long_edges for edge in edges)
    return dict(path=str(path), plan=plan, nodes=nodes, dependencies=deps, chain=chain,
                reuse_edges=edges, unmatched_reuse_references=unmatched,
                longest_path_has_reuse_edge=any_longest_reuse_edge)


def _unit_tests():
    equal = longest_path(["a", "b", "c"], {"a": [], "b": [], "c": ["a", "b"]})
    assert equal["vertices"] == 2 and equal["edges"] == 1
    assert {("a", "c"), ("b", "c")} <= equal["longest_edges"]
    chain = longest_path(["a", "b", "c", "d"],
                         {"a": [], "b": ["a"], "c": ["b"], "d": ["c"]})
    assert chain["vertices"] == 4 and chain["edges"] == 3
    try:
        longest_path(["a", "b"], {"a": ["b"], "b": ["a"]})
    except ValueError as exc:
        assert "cycle" in str(exc)
    else:
        raise AssertionError("cycle guard did not fire")
    try:
        longest_path(["a"], {"a": ["missing"]})
    except ValueError as exc:
        assert "dangling" in str(exc)
    else:
        raise AssertionError("dangling dependency guard did not fire")


def _describe(values):
    s = pd.Series(values, dtype="float64")
    return dict(mean=float(s.mean()), median=float(s.median()), max=float(s.max()))


def main():
    _unit_tests()
    results = pd.read_csv(FACTORIAL / "results.csv")
    rows = []
    per_method = {method: [] for method in METHODS}
    for n in range(2, 49):
        case = f"R{n}"
        by_method = {}
        for method in METHODS:
            record = results[(results.case == case) & (results.method == method)]
            if len(record) != 1 or str(record.iloc[0].valid).lower() != "true":
                raise ValueError(f"missing or invalid saved result for {case}/{method}")
            info = inspect_plan(case, method)
            by_method[method] = info
            per_method[method].append(dict(
                case=case, headroom=float(record.iloc[0].headroom),
                drain_count=int(record.iloc[0].drain_count),
                longest_chain_actions=info["chain"]["vertices"],
                longest_chain_edges=info["chain"]["edges"],
                primitive_actions=len(info["nodes"]),
                physical_release_acquire_edges=len(info["reuse_edges"]),
                longest_path_has_physical_reuse_edge=info["longest_path_has_reuse_edge"],
                physical_reuse_edges_on_any_longest_path=sum(
                    edge in info["chain"]["longest_edges"] for edge in info["reuse_edges"]),
                unmatched_reuse_references=len(info["unmatched_reuse_references"]),
                plan_path=info["path"]))

        with_reuse = by_method["Bridge-only"]
        no_reuse = by_method["Bridge-only-Reuse"]
        # Remove only direct, lifetime-matched physical release->acquire edges.
        reduced = longest_path(list(with_reuse["dependencies"]), with_reuse["dependencies"],
                               frozenset(with_reuse["reuse_edges"]))
        alternate_paths = sum(has_alternate_path(parent, child, with_reuse["dependencies"],
                               frozenset(with_reuse["reuse_edges"]))
                              for parent, child in with_reuse["reuse_edges"])
        left = with_reuse["chain"]["vertices"]
        right = no_reuse["chain"]["vertices"]
        row = {"case": case}
        prefixes = {"SW": "sw", "Bridge-only": "bridge_reuse",
                    "Bridge-only-Reuse": "bridge_no_reuse", "SW-Reuse": "sw_no_reuse"}
        for method in METHODS:
            m = next(x for x in per_method[method] if x["case"] == case)
            prefix = prefixes[method]
            row[f"{prefix}_headroom"] = m["headroom"]
            row[f"{prefix}_drain_count"] = m["drain_count"]
            row[f"{prefix}_longest_chain_actions"] = m["longest_chain_actions"]
            row[f"{prefix}_longest_chain_edges"] = m["longest_chain_edges"]
            row[f"{prefix}_physical_release_acquire_edges"] = m["physical_release_acquire_edges"]
            row[f"{prefix}_longest_path_has_physical_reuse_edge"] = m["longest_path_has_physical_reuse_edge"]
        row.update(bridge_chain_minus_no_reuse=left-right,
                   bridge_chain_after_lifecycle_edge_deletion=reduced["vertices"],
                   bridge_chain_drop_after_edge_deletion=left-reduced["vertices"],
                   bridge_lifecycle_edges_removed=len(with_reuse["reuse_edges"]),
                   bridge_lifecycle_edges_with_alternate_path=alternate_paths,
                   bridge_lifecycle_edges_on_any_longest_path=sum(
                       edge in with_reuse["chain"]["longest_edges"] for edge in with_reuse["reuse_edges"]),
                   bridge_unmatched_reuse_references=len(with_reuse["unmatched_reuse_references"]))
        rows.append(row)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    rounds = pd.DataFrame(rows)
    rounds.to_csv(OUTPUT / "rounds.csv", index=False)
    summaries = {}
    summary_rows = []
    for method in ("SW", "Bridge-only", "Bridge-only-Reuse"):
        data = per_method[method]
        metrics = {"headroom": _describe([x["headroom"] for x in data]),
                   "drain_count_mean": float(pd.Series([x["drain_count"] for x in data]).mean()),
                   "longest_chain_actions_mean": float(pd.Series([x["longest_chain_actions"] for x in data]).mean()),
                   "longest_chain_actions_max": max(x["longest_chain_actions"] for x in data)}
        summaries[method] = metrics
        summary_rows.append(dict(method=method, rounds=47, headroom_mean=metrics["headroom"]["mean"],
            headroom_median=metrics["headroom"]["median"], headroom_max=metrics["headroom"]["max"],
            drain_count_mean=metrics["drain_count_mean"],
            longest_chain_actions_mean=metrics["longest_chain_actions_mean"],
            longest_chain_actions_max=metrics["longest_chain_actions_max"]))
    sw_reuse = per_method["SW-Reuse"]
    summaries["SW-Reuse"] = {"headroom_mean": _describe([x["headroom"] for x in sw_reuse])["mean"],
                              "headroom_max": max(x["headroom"] for x in sw_reuse)}
    summary_rows.append(dict(method="SW-Reuse", rounds=47,
        headroom_mean=summaries["SW-Reuse"]["headroom_mean"],
        headroom_median="", headroom_max=summaries["SW-Reuse"]["headroom_max"],
        drain_count_mean="", longest_chain_actions_mean="", longest_chain_actions_max=""))

    deltas = rounds["bridge_chain_minus_no_reuse"]
    comparisons = {"reuse_plan_longer_than_no_reuse": int((deltas > 0).sum()),
                   "equal": int((deltas == 0).sum()),
                   "reuse_plan_shorter_than_no_reuse": int((deltas < 0).sum())}
    bridge_edges = [x for x in per_method["Bridge-only"]]
    reuse_edge_summary = dict(rounds=47,
        rounds_with_physical_release_acquire_edges=sum(
            x["physical_release_acquire_edges"] > 0 for x in bridge_edges),
        total_physical_release_acquire_edges=sum(
            x["physical_release_acquire_edges"] for x in bridge_edges),
        rounds_with_any_longest_path_containing_such_edge=sum(
            x["longest_path_has_physical_reuse_edge"] for x in bridge_edges),
        rounds_with_unmatched_reuse_reference=sum(
            x["unmatched_reuse_references"] > 0 for x in bridge_edges))
    deletion = dict(rounds=47,
        cases_chain_shortened=int((rounds.bridge_chain_drop_after_edge_deletion > 0).sum()),
        cases_unchanged=int((rounds.bridge_chain_drop_after_edge_deletion == 0).sum()),
        cases_with_edges_but_unchanged=int(((rounds.bridge_lifecycle_edges_removed > 0)
                                           & (rounds.bridge_chain_drop_after_edge_deletion == 0)).sum()),
        total_edges_removed=int(rounds.bridge_lifecycle_edges_removed.sum()),
        total_removed_edges_with_retained_alternate_path=int(
            rounds.bridge_lifecycle_edges_with_alternate_path.sum()),
        total_removed_edges_on_some_original_longest_path=int(
            rounds.bridge_lifecycle_edges_on_any_longest_path.sum()),
        after_deletion_equal_to_no_reuse=int((rounds.bridge_chain_after_lifecycle_edge_deletion
                                              == rounds.bridge_no_reuse_longest_chain_actions).sum()),
        after_deletion_longer_than_no_reuse=int((rounds.bridge_chain_after_lifecycle_edge_deletion
                                                 > rounds.bridge_no_reuse_longest_chain_actions).sum()),
        after_deletion_shorter_than_no_reuse=int((rounds.bridge_chain_after_lifecycle_edge_deletion
                                                 < rounds.bridge_no_reuse_longest_chain_actions).sum()),
        max_chain_drop=int(rounds.bridge_chain_drop_after_edge_deletion.max()),
        total_unmatched_reuse_references=int(rounds.bridge_unmatched_reuse_references.sum()))
    payload = dict(input_scope="saved Stage3 plans and factorial results, R2-R48 only",
        rounds=47, methods=METHODS, chain_ontology="primitive action DAG nodes; unit vertex weight",
        summaries=summaries, bridge_reuse_vs_no_reuse_chain_comparison=comparisons,
        physical_lifecycle_reuse_edges=reuse_edge_summary,
        topology_only_edge_deletion=deletion,
        unit_dp_checks=dict(equal_longest_paths=True, vertex_vs_edge_offset=True,
                            cycle_rejected=True, dangling_dependency_rejected=True),
        sources={"SW": str(AUDIT), "other_plans": str(FACTORIAL / "plans"),
                 "results_csv": str(FACTORIAL / "results.csv")})
    (OUTPUT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")

    summary_frame = pd.DataFrame(summary_rows)
    detail_cols = ["case", "sw_longest_chain_actions", "bridge_reuse_longest_chain_actions",
                   "bridge_no_reuse_longest_chain_actions", "bridge_chain_minus_no_reuse",
                   "bridge_reuse_physical_release_acquire_edges",
                   "bridge_reuse_longest_path_has_physical_reuse_edge",
                   "bridge_lifecycle_edges_with_alternate_path",
                   "bridge_chain_after_lifecycle_edge_deletion", "bridge_chain_drop_after_edge_deletion"]
    details = rounds[detail_cols].to_markdown(index=False)
    methods_table = summary_frame.to_markdown(index=False, floatfmt=".2f")
    text = ["# 4.5 Stage3 DAG 补充统计", "## 范围与口径",
        "只读已保存 factorial CSV 与 plan dict，统计 R2–R48 共 47 轮；R1 初始化排除。没有运行 Stage3 planner、LP/Gurobi 或任何求解。headroom 与 drain count 直接取保存 results.csv。",
        "依赖链使用保存 phased DAG 的 primitive action nodes，每个 node 权重为 1；最长链 actions = 最长路径顶点数，edges = 顶点数 − 1。每个 plan 都验证 node ID 唯一、依赖无 dangling key、DAG 无环，且 DAG node 数等于 executed primitive action 数。全部方法因此采用同一计数 ontology。",
        "物理 release→acquire 边只认直接 DAG dependency，且 release/acquire 的 physicalGpuId 相同，并由 acquire 的 reuseDependencyActionKey 精确指向该 release action。没有把 generic reuse 标记或不同设备间排序算作物理生命周期复用边。",
        "## 汇总", methods_table,
        f"Bridge-only（复用开启）对 Bridge-only-Reuse（复用关闭）的最长链比较：复用开启更长 {comparisons['reuse_plan_longer_than_no_reuse']}/47，相等 {comparisons['equal']}/47，复用开启更短 {comparisons['reuse_plan_shorter_than_no_reuse']}/47。",
        "## 物理生命周期边与最长路径",
        f"Bridge-only 的 47 份 plan 中，{reuse_edge_summary['rounds_with_physical_release_acquire_edges']} 轮含至少一条经物理 ID 和精确 release key 匹配的 release→acquire 边；共 {reuse_edge_summary['total_physical_release_acquire_edges']} 条。用前向/后向 DP 检查所有最长路径（不任意选一条 tie path），{reuse_edge_summary['rounds_with_any_longest_path_containing_such_edge']} 轮至少存在一条最长路径包含此类边。未匹配的 reuse 引用轮数：{reuse_edge_summary['rounds_with_unmatched_reuse_reference']}。",
        "## 仅删除生命周期边的拓扑诊断",
        f"对 Bridge-only saved DAG 逐轮仅删除上述直接物理 release→acquire 边，其他边、节点、绑定和计划动作全部保留，然后重算 unit-weight longest chain。47 轮中链长缩短 {deletion['cases_chain_shortened']} 轮、不变 {deletion['cases_unchanged']} 轮；含待删边但链长不变为 {deletion['cases_with_edges_but_unchanged']} 轮，最大缩短 {deletion['max_chain_drop']} 个 action。{deletion['total_edges_removed']} 条被删边中，{deletion['total_removed_edges_with_retained_alternate_path']} 条在删除后仍有其他依赖路径连接相同 release/acquire 节点，{deletion['total_removed_edges_on_some_original_longest_path']} 条属于原图至少一条最长链。删除后链长与单独生成的 no-reuse plan 相等 {deletion['after_deletion_equal_to_no_reuse']} 轮、更长 {deletion['after_deletion_longer_than_no_reuse']} 轮、更短 {deletion['after_deletion_shorter_than_no_reuse']} 轮。替代路径和其余依赖仍被保留；这个拓扑诊断不等同于重新规划 no-reuse。两个独立 plan 的链长比较还会受到物理设备绑定及 planner action ordering 改变影响，不能解释成仅由这些边造成。",
        "## 逐轮结果", details,
        f"完整逐轮 CSV：`{OUTPUT / 'rounds.csv'}`。统计 JSON：`{OUTPUT / 'summary.json'}`。单位测试通过：equal-longest-path tie 覆盖两条最长边、顶点/边长度相差 1、cycle guard 与 dangling dependency guard。"]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n\n".join(text) + "\n", encoding="utf-8")
    print(json.dumps({"rounds": 47, "summary": summaries,
                      "comparison": comparisons, "reuse_edges": reuse_edge_summary,
                      "edge_deletion": deletion}, indent=2))


if __name__ == "__main__":
    main()

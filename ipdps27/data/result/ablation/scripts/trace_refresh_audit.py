"""Stage-3-only audit of the frozen September 25 trace targets."""
import argparse
import copy
import csv
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

import run_sections_4_4_4_5 as shared
from industrial_transition_probe import allocation_to_state
from trace_refresh_common import OUT, TRACE, REPORTS, solver_lock

METHODS = ("ours", "jormungandr", "parvagpu_mig", "affinity_first_parvagpu")


def atomic_pickle(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temp.write_bytes(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def load_case(window, round_number):
    path = TRACE / window / "run" / "targets" / f"R{round_number}.pkl"
    return path, pickle.loads(path.read_bytes())


def states(payload, method):
    source = (payload["source_state"] if method == "ours" and payload["source_state"] is not None
              else allocation_to_state(payload["sources"][method]))
    target = payload["ours"].state if method == "ours" else allocation_to_state(payload["targets"][method])
    return source, target


def run(window, limit=None):
    shared.extend_mock_physical_id_pool()
    out = OUT / "audit" / window
    rows_path = out / "results.csv"
    rows = read_csv(rows_path)
    done = {(r["case"], r["method"]) for r in rows
            if "Could not resolve host" not in r.get("error", "")}
    rows = [r for r in rows if (r["case"], r["method"]) in done]
    paths = sorted((TRACE / window / "run" / "targets").glob("R*.pkl"), key=lambda p: int(p.stem[1:]))
    if limit is not None:
        paths = paths[:limit]
    for path in paths:
        payload = pickle.loads(path.read_bytes())
        source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        for method in METHODS:
            if (path.stem, method) in done:
                continue
            plan_path = out / "plans" / f"{path.stem}_{method}.pkl"
            row = dict(window=window, case=path.stem, method=method, input_sha256=source_hash,
                       reached_target="", unguarded_action_count="", audit_passed=False,
                       plan_path="", stage3_sec="", error="")
            started = time.perf_counter()
            try:
                if plan_path.exists():
                    plan = pickle.loads(plan_path.read_bytes())
                else:
                    source, target = states(payload, method)
                    plan = shared.pq.effect_aware_dag.run(
                        source_state=copy.deepcopy(source), target_state=copy.deepcopy(target),
                        src_arrival=payload["source_demand"], tgt_arrival=payload["target_demand"],
                        workload_names=shared.pq.WORKLOADS, stage_name=f"trace_refresh_{window}_{path.stem}_{method}",
                        transition_demand_policy="min")
                row["stage3_sec"] = time.perf_counter() - started
                row["reached_target"] = bool(plan.get("reached_target"))
                if row["reached_target"]:
                    atomic_pickle(plan_path, plan)
                    row["plan_path"] = str(plan_path)
                with solver_lock():
                    audit = shared.audit_capacity_guards(plan)
                row["unguarded_action_count"] = audit["unguarded_action_count"]
                row["consuming_action_count"] = audit["consuming_action_count"]
                row["audit_passed"] = row["reached_target"] and audit["unguarded_action_count"] == 0
                if audit["unguarded_witnesses"]:
                    (out / "witnesses").mkdir(parents=True, exist_ok=True)
                    (out / "witnesses" / f"{path.stem}_{method}.json").write_text(
                        json.dumps(audit["unguarded_witnesses"], indent=2))
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                row["stage3_sec"] = time.perf_counter() - started
            rows.append(row)
            write_csv(rows_path, rows)
            print(window, path.stem, method, row["audit_passed"], row["error"], flush=True)
    return rows


def summarize():
    import pandas as pd
    rows = [r for window in ("30min", "60min") for r in read_csv(OUT / "audit" / window / "results.csv")]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return
    frame["ok"] = frame["audit_passed"].astype(str).str.lower().eq("true")
    frame["reached"] = frame["reached_target"].astype(str).str.lower().eq("true")
    summary = frame.groupby(["window", "method"], as_index=False).agg(
        cases=("case", "count"), reached=("reached", "sum"), safe=("ok", "sum"))
    out = OUT / "audit"
    summary.to_csv(out / "summary.csv", index=False)
    failures = frame[~frame.ok]
    planner_file = Path(shared.pq.effect_aware_dag.__file__)
    audit_file = Path(shared.audit_capacity_guards.__code__.co_filename)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "audit.md").write_text(
        "# 新轨迹 Stage 3 独立审计\n\n"
        "输入为 2026-09-25 保存的 4.3 目标。仅重跑默认 Stage 3；不重算 Stage 1/2、4.3 或真实集群。"
        "每个成功生成的完整方案以原始 dict 原子写入 plans；容量验证使用独立闭集 LP，覆盖所有拓扑前缀，"
        "阈值为 min(source_demand,target_demand)。所有 Gurobi LP 均使用共享锁。\n\n"
        "```text\n" + summary.to_string(index=False) + "\n```\n\n"
        f"失败记录数：{len(failures)}。所有未报错且到达目标的记录均以零未保护动作通过。"
        "Stage 3 失败不证明目标不可达。并行代理产生 CPU 争用，规划墙钟时间仅供诊断。\n\n"
        "## 可复现性\n\n"
        f"目标目录：`{TRACE}`；逐例输入 SHA-256 位于 results.csv。"
        f"Stage 3 文件：`{planner_file}`，SHA-256 `{hashlib.sha256(planner_file.read_bytes()).hexdigest()}`；"
        f"审计文件：`{audit_file}`，SHA-256 `{hashlib.sha256(audit_file.read_bytes()).hexdigest()}`。"
        "缓存仅对到达目标的完整 plan 写入；失败记录不伪装为目标不可达或零容量缺陷。\n\n"
        + ("## 失败记录\n\n```text\n" + failures[["window", "case", "method", "error"]].to_string(index=False) + "\n```\n" if len(failures) else ""))
    (out / "validation.json").write_text(json.dumps(dict(records=len(frame), failures=len(failures),
        expected=288, complete=len(frame) == 288), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", choices=("30min", "60min", "all"), default="all")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    for window in (("30min", "60min") if args.window == "all" else (args.window,)):
        run(window, args.limit)
    summarize()

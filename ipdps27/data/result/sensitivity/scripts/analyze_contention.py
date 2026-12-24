#!/usr/bin/env python3
"""Join contention_harness.py windows with DCGM and turbostat samples.

Per window and driven runtime: completion rate over [t0+SKIP_S, t1), ratio to
the isolated profile on node1-gpu1 (profile/newest_v3/catalog_report.csv,
wall_mu) and to this run's own isolated baseline (lock part, default clock,
same batch), the target GPU's mean SM clock / power / share of samples with
the SW power cap event (DCGM field 112, bit 0x4), and the busy MHz of the
runtime's CPU-pool core (turbostat).

Usage: analyze_contention.py <run dir>
Writes <run dir>/analysis/{windows.csv,conditions.csv,resnet.csv}.
"""
from __future__ import annotations

import csv
import gzip
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[2] / "profile" / "newest_v3" / "catalog_report.csv"
SKIP_S = 10.0
SW_POWER_CAP, HW_SLOWDOWN = 0x4, 0x8 | 0x40 | 0x80
POOL = "2,58;4,60;6,62;8,64;10,66;12,68;14,70;16,72;18,74;20,76;22,78;24,80;26,82;28,84;30,86;32,88".split(";")


def read_text(path: Path) -> str:
    """Plain or gzip-compressed (the committed raw files are .gz)."""
    gz = path.with_name(path.name + ".gz")
    return gzip.open(gz, "rt").read() if not path.exists() and gz.exists() else path.read_text()


def dcgm(path: Path) -> dict[int, list[tuple[float, float, float, int]]]:
    out = defaultdict(list)
    for line in read_text(path).splitlines():
        p = line.split()
        if len(p) >= 9 and p[1] == "GPU" and p[3].isdigit():
            try:
                out[int(p[2])].append((float(p[0]), float(p[3]), float(p[5]), int(p[7])))
            except ValueError:
                pass
    return out


def turbostat(path: Path) -> dict[int, list[tuple[float, float, float]]]:
    out = defaultdict(list)
    for line in read_text(path).splitlines():
        p = line.split("\t")
        if len(p) >= 4 and p[1].isdigit():
            try:
                out[int(p[1])].append((float(p[0]), float(p[2]), float(p[3])))
            except ValueError:
                pass
    return out


def mean(xs):
    return round(statistics.mean(xs), 3) if xs else ""


def main() -> int:
    run = Path(sys.argv[1])
    profiled = {(r["workload"], r["profile"], int(r["batch"])): float(r["wall_mu"])
                for r in csv.DictReader(REPORT.open()) if r["gpu"] == "node1-gpu1"}
    prof_gpu0 = {(r["workload"], r["profile"], int(r["batch"])): (float(r["wall_mu"]), 1000.0 * int(r["batch"]) / float(r["compute_mu"]))
                 for r in csv.DictReader(REPORT.open()) if r["gpu"] == "node1-gpu0"}
    win = {w["window"]: w for w in csv.DictReader((run / "windows.csv").open())}
    rows = list(csv.DictReader((run / "window_summary.csv").open()))
    gpus = dcgm(run / "dcgm_node1.log")
    cpus = turbostat(run / "turbostat_node1.log")

    def gpu_stats(gpu: int, a: float, b: float) -> dict:
        s = [x for x in gpus.get(gpu, []) if a <= x[0] < b]
        return {"sm_mhz": mean([x[1] for x in s]), "sm_mhz_min": min((x[1] for x in s), default=""),
                "power_w": mean([x[2] for x in s]),
                "power_cap_share": round(sum(1 for x in s if x[3] & SW_POWER_CAP) / len(s), 3) if s else "",
                "hw_slowdown_share": round(sum(1 for x in s if x[3] & HW_SLOWDOWN) / len(s), 3) if s else ""}

    def cpu_stats(cpu: int, a: float, b: float) -> tuple:
        s = [x for x in cpus.get(cpu, []) if a <= x[0] < b + 1]
        return mean([x[1] for x in s]), mean([x[2] for x in s])

    # isolated baseline of this run: lock part, default clock, per batch
    base = defaultdict(list)
    for r in rows:
        if r["part"] == "lock" and r["clock_lock"] == "default" and r["role"] == "target":
            base[int(r["batch"])].append(float(r["rate"]))
    base = {b: statistics.mean(v) for b, v in base.items()}

    out = []
    for r in rows:
        w = win[r["window"]]
        a, b = float(w["t0"]) + SKIP_S, float(w["t1"])
        gpu = int(r["runtime"].split("-")[1][1:])
        slot = int(r["runtime"].split("-")[2][1:])
        cpu_set = next((x.split("cpu=")[1].split()[0] for x in [w["extra"]] if "cpu=" in x), POOL[gpu * 8 + slot])
        c0 = [int(x) for x in cpu_set.split(",")]
        busy0, mhz0 = cpu_stats(c0[0], a, b)
        busy1, mhz1 = cpu_stats(c0[1], a, b) if len(c0) > 1 else ("", "")
        key = (r["workload"], r["profile"], int(r["batch"]))
        rate = float(r["rate"])
        prof = profiled.get(key) if gpu == 1 else (prof_gpu0.get(key) or (None,))[0]
        row = {**{k: r[k] for k in ("window", "part", "condition", "layout", "clock_lock", "rep", "runtime", "role", "workload",
                                    "profile", "batch", "offered_rps", "completed", "errors", "rate", "gpu_ms_median",
                                    "gpu_ms_p10", "gpu_ms_p90", "queue_ms_median")},
               "profiled_rate": prof or "", "over_profiled": round(rate / prof, 4) if prof else "",
               "over_isolated_run": round(rate / base[int(r["batch"])], 4) if r["role"] == "target" and r["workload"] == "vit_base_image" and int(r["batch"]) in base else "",
               **gpu_stats(gpu, a, b), "cpu_set": cpu_set, "cpu0_busy": busy0, "cpu0_mhz": mhz0, "cpu1_busy": busy1, "cpu1_mhz": mhz1,
               "extra": r["extra"]}
        if r["workload"] == "resnet50_image":
            lat_slow = ""  # filled from samples below
            row["slow_share"] = lat_slow
        out.append(row)

    # resnet: share of requests in the slow state (GPU time > 5.8 ms; fast ~4.7-5.0, slow ~6.0-6.7 in E1)
    resnet_windows = {r["window"] for r in out if r["workload"] == "resnet50_image"}
    if resnet_windows:
        lat = defaultdict(list)
        for s in csv.DictReader(read_text(run / "samples.csv").splitlines()):
            if s["window"] in resnet_windows and "resnet" in s["runtime"] and not s["error"] and s["runtimeLatencyMs"]:
                w = win[s["window"]]
                if float(w["t0"]) + SKIP_S <= float(s["completed"]) < float(w["t1"]):
                    lat[s["window"]].append(float(s["runtimeLatencyMs"]))
        for r in out:
            if r["workload"] == "resnet50_image" and lat.get(r["window"]):
                v = lat[r["window"]]
                r["slow_share"] = round(sum(1 for x in v if x > 5.8) / len(v), 3)

    an = run / "analysis"
    an.mkdir(exist_ok=True)
    fields = list(dict.fromkeys(k for r in out for k in r))
    with (an / "windows.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(out)

    # conditions: target rows aggregated over reps
    agg = defaultdict(list)
    for r in out:
        if r["role"] == "target":
            agg[(r["part"], r["layout"], r["condition"], r["clock_lock"], r["batch"], r["extra"] if r["part"] == "resnet" else "")].append(r)
    cond = []
    for (part, layout, c, lock, batch, extra), rs in agg.items():
        def m(k):
            v = [float(x[k]) for x in rs if x[k] not in ("", None)]
            return (round(statistics.mean(v), 4), round(min(v), 4), round(max(v), 4)) if v else ("", "", "")
        o = {"part": part, "layout": layout, "condition": c, "clock_lock": lock, "batch": batch, "extra": extra, "n": len(rs)}
        for k in ("rate", "over_profiled", "over_isolated_run", "gpu_ms_median", "sm_mhz", "power_w", "power_cap_share",
                  "cpu0_mhz", "cpu0_busy", "cpu1_busy", "slow_share"):
            if any(k in x for x in rs):
                o[k], o[k + "_min"], o[k + "_max"] = m(k) if all(k in x for x in rs) else ("", "", "")
        cond.append(o)
    cfields = list(dict.fromkeys(k for r in cond for k in r))
    with (an / "conditions.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cfields)
        wr.writeheader()
        wr.writerows(cond)
    for o in cond:
        print({k: o[k] for k in ("part", "layout", "condition", "clock_lock", "batch", "n", "over_profiled", "over_isolated_run",
                                 "gpu_ms_median", "sm_mhz", "power_w", "power_cap_share") if k in o},
              o.get("extra", ""), o.get("slow_share", ""), o.get("cpu0_mhz", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

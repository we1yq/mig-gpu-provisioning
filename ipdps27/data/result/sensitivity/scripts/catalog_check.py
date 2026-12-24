#!/usr/bin/env python3
"""Catalog spot check: saturated 1g b1 with the CPU-pool entry (both
hyperthreads) vs one logical CPU, against profile/newest_v3/catalog_report.csv.

Usage: catalog_check.py <run dir> [<run dir> ...]   (contention_harness.py --parts catalogcheck)
Writes <first run>/analysis/catalog_check.csv and prints one row per GPU x workload x pinning.
"""
import csv
import gzip
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[2] / "profile" / "newest_v3" / "catalog_report.csv"
SKIP_S = 10.0


def read_text(path: Path) -> str:
    gz = path.with_name(path.name + ".gz")
    return gzip.open(gz, "rt").read() if not path.exists() and gz.exists() else path.read_text()


def turbostat(path: Path) -> dict:
    out = defaultdict(list)
    for line in read_text(path).splitlines():
        p = line.split("\t")
        if len(p) >= 4 and p[1].isdigit():
            try:
                out[int(p[1])].append((float(p[0]), float(p[2]), float(p[3])))
            except ValueError:
                pass
    return out


def main() -> None:
    report = {(r["gpu"], r["workload"], r["profile"]): r for r in csv.DictReader(REPORT.open()) if r["batch"] == "1"}
    catalog = {}  # min over the three GPUs, as build_catalog_newest_v3.py
    for (gpu, w, prof), r in report.items():
        catalog[(w, prof)] = min(catalog.get((w, prof), 1e9), float(r["wall_mu"]))
    groups = defaultdict(list)
    for d in map(Path, sys.argv[1:]):
        node = next(p.name.removeprefix("turbostat_").removesuffix(".log").removesuffix(".log.gz")
                    for p in d.glob("turbostat_*"))
        win = {w["window"]: w for w in csv.DictReader((d / "windows.csv").open())}
        cpus = turbostat(d / f"turbostat_{node}.log")
        for r in csv.DictReader((d / "window_summary.csv").open()):
            w = win[r["window"]]
            a, b = float(w["t0"]) + SKIP_S, float(w["t1"])
            cpu_set = [int(c) for c in w["extra"].split("cpu=")[1].split()[0].split(",")]
            busy = [st.mean(x[1] for x in cpus[c] if a <= x[0] < b + 1) for c in cpu_set]
            mhz = [st.mean(x[2] for x in cpus[c] if a <= x[0] < b + 1) for c in cpu_set]
            gpu = w["layout"].split()[0]
            groups[(gpu, r["workload"], r["profile"], r["condition"].removeprefix("pin="))].append(
                (float(r["rate"]), float(r["gpu_ms_median"]), busy, mhz))
    rows = []
    for (gpu, wl, profile, pin), v in sorted(groups.items()):
        rep = report[(gpu, wl, profile)]
        prof = float(rep["wall_mu"])
        rate = st.mean(x[0] for x in v)
        rows.append({"gpu": gpu, "workload": wl, "profile": profile, "pin": pin, "windows": len(v),
                     "rates": " ".join(f"{x[0]:.1f}" for x in v), "rate_mean": round(rate, 2),
                     "profiled_wall_mu": prof, "over_profiled": round(rate / prof, 4),
                     "catalog_mu": catalog[(wl, profile)], "over_catalog": round(rate / catalog[(wl, profile)], 4),
                     "gpu_ms_median": round(st.mean(x[1] for x in v), 3),
                     "profiled_gpu_ms": round(1000.0 / float(rep["compute_mu"]), 3),
                     "cpu_busy": "/".join(f"{st.mean(x[2][i] for x in v):.0f}" for i in range(len(v[0][2]))),
                     "cpu_mhz": "/".join(f"{st.mean(x[3][i] for x in v):.0f}" for i in range(len(v[0][3])))})
    out = Path(sys.argv[1]) / "analysis"
    out.mkdir(exist_ok=True)
    with (out / "catalog_check.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()

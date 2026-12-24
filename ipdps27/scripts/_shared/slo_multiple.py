#!/usr/bin/env python3
"""SLO violations at a multiple of the catalog SLO (data only).

A completed request violates when its client latency exceeds K x SLO:
vision end-to-end latency > K x latency SLO; LLM client TTFT > K x TTFT SLO
or TPOT > K x TPOT SLO (TTFT as in e1_analyze.llm_token_latency_ms).  Failed
requests (404, sender overload) are counted separately.  Windows, rounds and
the request-to-window assignment are e1_analyze.makespan_window_metrics';
this calls it with every SLO scaled by K and reads its late_unadjusted
column.  The router-adjusted late count (e1_analyze's `late`, at K = 1) is
listed for reference.

With --rtt R the threshold is K x SLO + R ms (vision latency and LLM TTFT;
TPOT unchanged), R being the router <-> runtime round trip (e1_analyze uses
2 ms).

Usage: slo_multiple.py [--k 1,2] [--rtt 0] [--rounds 3-12] <run_dir> [<run_dir> ...]
Prints one row per run and window and writes nothing.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e1_analyze_slo", HERE / "e1_analyze.py")
ea = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ea
spec.loader.exec_module(ea)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", default="1,2")
    ap.add_argument("--rounds", default="3-12")
    ap.add_argument("--rtt", type=float, default=0.0, help="ms added to the vision and TTFT thresholds")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    ks = [float(x) for x in a.k.split(",")]
    lo, hi = (int(x) for x in a.rounds.split("-"))
    slo, token_slo = ea.slo_ms(), ea.llm_token_slo_ms()
    header = ["run", "window", "offered", "failed"] + [f"over_{k:g}x_slo+{a.rtt:g}ms" for k in ks] + ["late_router_adjusted"]
    print("\t".join(header))
    for run in map(Path, a.runs):
        requests = ea.load_requests(run)
        per_k = {}
        for k in ks:
            rows = ea.makespan_window_metrics(run, requests, {w: k * v + a.rtt for w, v in slo.items()},
                                              {w: (k * t + a.rtt, k * p) for w, (t, p) in token_slo.items()})
            per_k[k] = [r for r in rows if lo <= int(r["live_round"]) <= hi]
        for window in ("makespan", "steady"):
            base = [r for r in per_k[ks[0]] if r["window"] == window]
            offered = sum(int(r["offered"]) for r in base)
            failed = sum(int(r["failed_outage_404"]) + int(r["failed_overload"]) + int(r["failed_other"]) for r in base)
            completed = offered - failed
            cells = [run.name, window, str(offered), str(failed)]
            for k in ks:
                n = sum(int(r["late_unadjusted"]) for r in per_k[k] if r["window"] == window)
                cells.append(f"{n} ({100 * n / completed:.1f}%)" if completed else "0")
            adj = sum(int(r["late"]) for r in base)
            cells.append(f"{adj} ({100 * adj / completed:.1f}%)" if completed else "0")
            print("\t".join(cells), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

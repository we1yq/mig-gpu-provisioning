"""Recorded ready capacity / commitment during the E1 transitions (2026-10-05).

Replaces Fig. 17 (completed requests per second / commitment), which mixes
arrival fluctuation and window edges into a throughput ratio and so cannot
show whether provisioned capacity ever fell below the commitment.

Ready capacity of a workload is the catalog mu of its ready, routed replicas
(the run's own catalog: v3 for the runs without a margin, v3 x 0.93 for the
margin runs), stepped at the recorded route_ready_add / stop_accepting_remove /
batch_effective events (e1_analyze.rebuild_ledger; every change in these runs
has an event, none falls back to the round start), plus the temporary
replicas rebuild_ledger skips (R'6 of both margin runs), whose option comes
from the plan's temporary place_instance.  Changes recorded at the same
instant settle together.  Commitment is the rate the
sender offers during the transition, min(old demand, new demand) per workload.
Per round, the plotted value is the minimum over the makespan window (first
action start to last action end) and over every workload with a nonzero
commitment, taken on the step function itself, not on per-second samples.
Rounds without actions have no window and are not plotted.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/slicewise-mpl")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import half_column

ROOT = Path(__file__).resolve().parent
E1_ROOT = ROOT.parent / "k8s-extension-go/experiments/three-gpu-live-20260926"
RESULTS = E1_ROOT / "cluster_results"
OUT = half_column.folder("e1_capacity")
COLORS = {"SliceWise": "#EB6A70", "SW-C": "#5B3A8A"}
PAIRS = {
    "no_margin": ({"SliceWise": "20260930T154846.076040Z", "SW-C": "20260930T161303.183531Z"}, list(range(2, 13))),
    "mu093": ({"SliceWise": "20260930T172233.426344Z", "SW-C": "20261001T065220.878695Z"}, list(range(3, 13))),
}

sys.path.insert(0, str(E1_ROOT))
import e1_analyze as ea  # noqa: E402


def temporary_steps(run: Path, ledger: list[dict], rounds: list[int]) -> dict[str, list[tuple[float, float]]]:
    """Capacity deltas of temporary replicas, which rebuild_ledger skips: they exist in neither the
    route snapshot before nor after their round.  Option from the plan's temporary place_instance."""
    mu = ea.catalog_mu(run)
    deltas: dict[str, list[tuple[float, float]]] = {}
    for rnd in rounds:
        before = ea.ready_routes(run / "snapshots" / f"r{rnd - 1:02d}_after.json") if rnd > 1 else {}
        after = ea.ready_routes(run / "snapshots" / f"r{rnd:02d}_after.json")
        plan = json.loads((run / "plans" / f"r{rnd:02d}_plan.json").read_text())
        temps = {}
        for node in plan["spec"]["actionDag"]["nodes"]:
            a = node["action"]
            if a.get("temporaryCapacity") and a.get("type") == "place_instance":
                start, end, profile = a["slot"]
                temps[f"{a['physical_gpu_id']}-s{start}-{end}-{profile}"] = (a["workload"], profile, int(a["batch"]))
        for r in ledger:
            rid = r.get("runtime_id") or ""
            if int(r["live_round"]) != rnd or not rid or rid in before or rid in after or not r.get("timestamp"):
                continue
            key = next((k for k in temps if rid.endswith(k)), None)
            if key is None:
                raise ValueError(f"R{rnd}: replica {rid} outside both snapshots and not a planned temporary replica")
            option = temps[key]
            sign = {"route_ready_add": 1.0, "stop_accepting_remove": -1.0}.get(r["event_type"])
            if sign is not None:
                deltas.setdefault(option[0], []).append((ea.utc(r["timestamp"]), sign * mu[option]))
    return deltas


def combined(base: list[tuple[float, float]], deltas: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Ready capacity after all changes at each event time (simultaneous events settle together)."""
    times = sorted({t for t, _ in base} | {t for t, _ in deltas})
    out = []
    for t in times:
        b = [cap for ts, cap in base if ts <= t]
        out.append((t, (b[-1] if b else 0.0) + sum(d for ts, d in deltas if ts <= t)))
    return out


def ratios(run_id: str, rounds: list[int]) -> pd.DataFrame:
    run = RESULTS / run_id
    ledger = list(csv.DictReader(open(run / "capacity_timeline.csv")))
    all_rounds = sorted({int(r["live_round"]) for r in ledger})
    base = ea.rebuild_ledger(run, ledger, all_rounds)
    temp = temporary_steps(run, ledger, all_rounds)
    steps = {w: combined(base.get(w, []), temp.get(w, [])) for w in set(base) | set(temp)}
    bounds = ea.plan_makespan_bounds(run, rounds)
    commitment = {int(w["live_round"]): json.loads(w["commitment_json"])
                  for w in csv.DictReader(open(run / "e1_windows.csv"))}
    rows = []
    for rnd in rounds:
        if rnd not in bounds:
            continue
        t0, t1 = bounds[rnd]
        for workload, commit in commitment[rnd].items():
            if float(commit) <= 0:
                continue
            series = steps.get(workload, [])
            before = [cap for t, cap in series if t <= t0]
            inside = [cap for t, cap in series if t0 < t <= t1]
            values = ([before[-1]] if before else []) + inside
            low = min(values) if values else 0.0
            rows.append(dict(round=rnd, workload=workload, window_s=t1 - t0, commitment_rps=float(commit),
                             min_ready_capacity_rps=low, ratio=low / float(commit)))
    return pd.DataFrame(rows)


def plot(frames: dict[str, pd.DataFrame], rounds: list[int], name: str) -> None:
    labels = [rf"$R^{{\prime}}_{{{i}}}$" for i in rounds]
    fig, ax = plt.subplots(figsize=(3.35, 0.95))
    ax.axhline(1.0, color="#30343B", linestyle=(0, (2.4, 1.7)), linewidth=0.9, label="Commitment")
    # SliceWise on top where the two coincide; SW-C drops stay visible below it.
    for method, marker, z in (("SliceWise", "o", 3), ("SW-C", "s", 2)):
        low = frames[method].groupby("round").ratio.min().reindex(rounds)
        ax.plot(rounds, low, color=COLORS[method], marker=marker, markersize=2.8, linewidth=1.0, label=method,
                zorder=z)
    ax.set_ylim(-0.03, 1.32)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylabel("Ready capacity /\ncommitment", labelpad=2, fontsize=5.8, linespacing=0.95)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#D9DEE7", linewidth=0.45)
    ax.set_axisbelow(True)
    ax.tick_params(pad=1.5, length=2.2, width=0.55, labelsize=5.8)
    ax.set_xticks(rounds, labels, fontsize=5.4)
    ax.tick_params(axis="x", pad=1.0)
    ax.set_xlim(rounds[0] - 0.6, rounds[-1] + 0.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.53, 1.26), ncol=3, frameon=False, fontsize=5.8,
              handlelength=1.6, columnspacing=1.0)
    fig.subplots_adjust(left=0.13, right=0.99, bottom=0.21, top=0.85)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=240)
    plt.close(fig)


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6, "pdf.fonttype": 42, "ps.fonttype": 42})
    for tag, (runs, rounds) in PAIRS.items():
        frames = {method: ratios(rid, rounds) for method, rid in runs.items()}
        pd.concat([f.assign(method=m) for m, f in frames.items()]).to_csv(
            OUT / f"e1_ready_capacity_over_commitment_{tag}.csv", index=False)
        plot(frames, rounds, f"e1_ready_capacity_over_commitment_{tag}")
        for method, f in frames.items():
            low = f.groupby("round").ratio.min()
            worst = f.loc[f.ratio.idxmin()]
            print(tag, method, "rounds below 1:", sorted(low[low < 1 - 1e-9].index.tolist()),
                  f"| min {worst.ratio:.3f} ({worst.workload}, R{int(worst['round'])})")
            print("   per round:", low.round(3).to_dict())


if __name__ == "__main__":
    main()

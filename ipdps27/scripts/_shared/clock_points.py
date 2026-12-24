#!/usr/bin/env python3
"""ViT 1g windows of both runs against the SM clock (README section 4.1).

y = rate / this run's isolated baseline (lock part, default clock, same batch),
x = mean SM clock / 1410; residual = y - x.  Only 1g ViT (target and 1g
neighbours), so every point compares with the same isolated option.

Usage: clock_points.py <main run dir> <diffmodel run dir>
Reads <run>/analysis/windows.csv (analyze_contention.py); writes
<main run>/analysis/vit_clock_points.csv and prints the residual summary.
"""
import csv
import statistics as st
import sys
from pathlib import Path


def main() -> None:
    rows = []
    for d in sys.argv[1:]:
        for r in csv.DictReader((Path(d) / "analysis" / "windows.csv").open()):
            r["run"] = Path(d).name
            rows.append(r)
    v = [r for r in rows if r["workload"] == "vit_base_image" and r["profile"] == "1g" and r["sm_mhz"] and r["part"] != "resnet"]
    base = {b: st.mean(float(r["rate"]) for r in v if r["part"] == "lock" and r["clock_lock"] == "default" and r["batch"] == b)
            for b in ("1", "16")}
    out = []
    for r in v:
        y, x = float(r["rate"]) / base[r["batch"]], float(r["sm_mhz"]) / 1410
        out.append({"run": r["run"], "window": r["window"], "part": r["part"], "layout": r["layout"],
                    "condition": r["condition"] if r["part"] != "lock" else "lock", "role": r["role"], "batch": r["batch"],
                    "sm_mhz": r["sm_mhz"], "power_w": r["power_w"], "power_cap_share": r["power_cap_share"],
                    "sm_over_1410": round(x, 4), "rate_over_isolated": round(y, 4), "over_profiled": r["over_profiled"],
                    "residual": round(y - x, 4)})
    res = [o["residual"] for o in out]
    print(f"isolated baseline {base}; n {len(res)} residual mean {st.mean(res):.4f} sd {st.pstdev(res):.4f} "
          f"min {min(res)} max {max(res)}")
    for b in ("1", "16"):
        rr = [o["residual"] for o in out if o["batch"] == b and o["sm_over_1410"] < 0.995]
        print(f"b{b} clock<1403: n {len(rr)} residual mean {st.mean(rr):.4f} range {min(rr)} {max(rr)}")
    xs, ys = [o["sm_over_1410"] for o in out], [o["rate_over_isolated"] for o in out]
    k = sum((x - 1) * (y - 1) for x, y in zip(xs, ys)) / sum((x - 1) ** 2 for x in xs)
    print(f"least-squares slope through (1,1): {k:.3f}")
    with (Path(sys.argv[1]) / "analysis" / "vit_clock_points.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()

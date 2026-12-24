"""Build a frozen Huawei-2025/BurstGPT pilot without planner-dependent selection."""
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from progressive_churn_simulation import NOMINAL_DEMAND, VISION_WORKLOADS, LANGUAGE_WORKLOADS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/mixed_public_trace_20260925"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    burst = OUT / "BurstGPT_without_fails_1.csv"
    if not burst.exists():
        shutil.copyfile("/tmp/BurstGPT_without_fails_1.csv", burst)
    huawei = ROOT.parent / "trace_plots/data/huawei2025_region5_requests.zip"
    hcounts = None
    rows = 0
    missing_timestamps = 0
    with zipfile.ZipFile(huawei) as archive:
        members = sorted(n for n in archive.namelist() if n.endswith(".csv"))
        for name in members:
            with archive.open(name) as f:
                frame = pd.read_csv(f, usecols=["time_frontend", "funcName", "userID", "podID"])
            missing_timestamps += int(frame.time_frontend.isna().sum())
            frame = frame.dropna(subset=["time_frontend"])
            assert (frame.time_frontend // 86400 == 30).all()
            frame["bin"] = ((frame.time_frontend-30*86400)//1800).astype(int)
            frame["function"] = (frame.funcName.astype(str)+"/"+frame.userID.astype(str)+"/"+
                                 frame.podID.str.rsplit("-", n=1).str[0])
            count = frame.groupby(["function", "bin"]).size()
            hcounts = count if hcounts is None else hcounts.add(count, fill_value=0)
            rows += len(frame)
    hmatrix = hcounts.unstack("bin", fill_value=0).reindex(columns=range(48), fill_value=0).fillna(0)
    ranking = hmatrix.sum(axis=1).rename("requests").reset_index().sort_values(
        ["requests", "function"], ascending=[False, True])
    ranking.to_csv(OUT / "huawei_function_ranking.csv", index=False)
    selected = ranking.head(3).function.tolist()

    df = pd.read_csv(burst)
    assert (df["Response tokens"] > 0).all()
    t = df.Timestamp.astype(float)
    df["day"] = (t//86400).astype(int)
    df["bin"] = ((t % 86400)//1800).astype(int)
    p, o, total = df["Request tokens"], df["Response tokens"], df["Total tokens"]
    df["workload"] = np.select([(p<=256)&(o<=128)&(total<=384),
                                (p<=1024)&(o<=512)&(total<=1536),
                                (p<=2048)&(o<=256)], LANGUAGE_WORKLOADS[:3],
                               default=LANGUAGE_WORKLOADS[3])
    days = sorted(d for d in df.day.unique() if df.day.min() < d < df.day.max())
    chosen_day = int(days[len(days)//2])
    daily = df.groupby(["day", "workload"]).size().unstack(fill_value=0)
    daily.to_csv(OUT / "burstgpt_day_counts.csv")
    bmatrix = df[df.day == chosen_day].groupby(["workload", "bin"]).size().unstack(fill_value=0)
    bmatrix = bmatrix.reindex(index=LANGUAGE_WORKLOADS, columns=range(48), fill_value=0).fillna(0)
    assert (bmatrix.sum(axis=1) > 0).all()
    raw = pd.DataFrame({w: hmatrix.loc[f].to_numpy()/1800 for w, f in zip(VISION_WORKLOADS, selected)})
    for w in LANGUAGE_WORKLOADS:
        raw[w] = bmatrix.loc[w].to_numpy()/1800
    raw.insert(0, "round", range(48))
    raw.insert(1, "hour", np.arange(48)/2)
    raw.to_csv(OUT / "raw_rates.csv", index=False)
    demand = raw.copy()
    scales = {}
    for w, mean in NOMINAL_DEMAND.items():
        scales[w] = mean / float(raw[w].mean())
        demand[w] *= scales[w]
    demand.to_csv(OUT / "demand.csv", index=False)
    meta = {
        "type": "cross-dataset trace-derived pilot; not a co-observed production cluster",
        "huawei": {"source": "https://github.com/sir-lab/data-release/blob/main/README_data_release_2025.md",
                   "download": "https://drive.google.com/file/d/102AFIHkEQHuvG8-hZeWHVFqXeeI-a8xS/view",
                   "file": str(huawei), "sha256": sha(huawei), "region": 5, "day": 30,
                   "rows": rows, "csv_parts": len(members),
                   "excluded_missing_frontend_timestamp": missing_timestamps,
                   "selection": "top three functions by request count; tie break function id; no planner results used",
                   "function_key": "funcName/userID/poolName", "mapping": dict(zip(VISION_WORKLOADS, selected))},
        "burstgpt": {"download": "https://github.com/HPMLL/BurstGPT/releases/download/v2.0/BurstGPT_without_fails_1.csv",
                     "file": str(burst), "sha256": sha(burst), "day": chosen_day,
                     "selection": "chronological middle observed day, excluding first and last boundary days",
                     "classes": ["p<=256,o<=128,total<=384", "else p<=1024,o<=512,total<=1536",
                                 "else p<=2048,o<=256", "else"],
                     "mapping": list(LANGUAGE_WORKLOADS),
                     "note": "Length classes proxy fixed serving cases; original models/token lengths are not replayed."},
        "epoch_seconds": 1800, "rounds": 48, "mean_demand": NOMINAL_DEMAND, "scale_factors": scales,
        "scale_rule": "match existing synthetic-churn nominal mean demand for each workload, fixed before solving",
        "time_alignment": "align relative day offsets; different datasets/dates, not common wall-clock observations",
        "zeros": "retained", "jitter": False, "floor": False, "common_shape_blending": False,
        "missing_bins": "no logged request -> zero; data outages cannot be excluded by request logs alone",
        "demand_sha256": sha(OUT / "demand.csv")}
    (OUT / "provenance.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(json.dumps(meta, indent=2))
    print(demand.describe().to_string())


if __name__ == "__main__":
    main()

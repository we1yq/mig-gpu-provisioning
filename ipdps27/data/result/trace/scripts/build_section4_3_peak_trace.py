"""Build frozen minute-rate traces and peak-window demands, without solving."""
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from build_mixed_public_trace import sha
import plan_quality_controlled as pq
import rerun_paths as rp

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results/mixed_public_trace_20260925_vit_moderate_seed71"
OUT = rp.results("trace", "results/section4_3_peak_trace_20260925")


def main():
    meta = json.loads((SOURCE / "provenance.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    names = list(pq.WORKLOADS)
    counts = pd.DataFrame(0, index=range(1440), columns=names, dtype="int64")
    for group in ("huawei", "burstgpt"):
        assert sha(Path(meta[group]["file"])) == meta[group]["sha256"]
    cache = OUT / "minute_counts.csv"
    if cache.exists():
        counts = pd.read_csv(cache)[names]
    else:
        reverse = {v: k for k, v in meta["huawei"]["mapping"].items()}
        with zipfile.ZipFile(meta["huawei"]["file"]) as archive:
            members = sorted(n for n in archive.namelist() if n.endswith(".csv"))
            for idx, name in enumerate(members):
                with archive.open(name) as f:
                    frame = pd.read_csv(f, usecols=["time_frontend", "funcName", "userID", "podID"])
                frame = frame.dropna(subset=["time_frontend"])
                assert (frame.time_frontend // 86400 == meta["huawei"]["day"]).all()
                key = frame.funcName.astype(str)+"/"+frame.userID.astype(str)+"/"+frame.podID.str.rsplit("-", n=1).str[0]
                frame["workload"] = key.map(reverse)
                frame = frame.dropna(subset=["workload"])
                frame["minute"] = ((frame.time_frontend % 86400)//60).astype(int)
                for (w, minute), n in frame.groupby(["workload", "minute"]).size().items():
                    counts.loc[minute, w] += int(n)
                if (idx+1) % 50 == 0:
                    print(f"Huawei: {idx+1}/{len(members)} files", flush=True)
        frame = pd.read_csv(meta["burstgpt"]["file"])
        frame = frame[(frame.Timestamp//86400).astype(int) == meta["burstgpt"]["day"]].copy()
        p, o, total = frame["Request tokens"], frame["Response tokens"], frame["Total tokens"]
        mapping = meta["burstgpt"]["mapping"]
        frame["workload"] = np.select([(p<=256)&(o<=128)&(total<=384),
                                      (p<=1024)&(o<=512)&(total<=1536),
                                      (p<=2048)&(o<=256)], mapping[:3], default=mapping[3])
        frame["minute"] = ((frame.Timestamp % 86400)//60).astype(int)
        for (w, minute), n in frame.groupby(["workload", "minute"]).size().items():
            counts.loc[minute, w] += int(n)
        counts.rename_axis("minute").to_csv(cache)
    old_raw = pd.read_csv(SOURCE / "raw_rates.csv")
    assert np.allclose(counts.groupby(np.arange(1440)//30).sum()[names]/1800, old_raw[names])
    raw = counts/60
    means = {w: 220.0 if "image" in w else 0.5 for w in names}
    scales = {w: means[w]/float(raw[w].mean()) for w in names}
    scaled = raw.mul(pd.Series(scales))
    assert np.allclose(scaled.mean(), pd.Series(means).reindex(scaled.columns))
    scaled.rename_axis("minute").to_csv(OUT / "minute_scaled_rates.csv")
    catalog = pq.build_feasible_option_df()
    refs = []
    for w in names:
        options = catalog[catalog.workload == w]
        options = options[options.profile_size == options.profile_size.min()]
        r = options.loc[options.mu.idxmax()]
        refs.append(dict(workload=w, profile=r.profile, batch=int(r.batch), mu=float(r.mu),
                         group="vision" if "image" in w else "language"))
    pd.DataFrame(refs).to_csv(OUT / "reference_throughputs.csv", index=False)
    common = dict(type="cross-dataset trace-derived offline window-peak experiment",
        huawei=meta["huawei"], burstgpt=meta["burstgpt"], vit_replacement=meta["vit_replacement"],
        mean_demand=means, scale_factors=scales, base_bin_seconds=60,
        scaling="fixed factor per workload; vision means 220 req/s, language means 0.5 req/s",
        reference="rounded group means of maximum SLO-qualified throughput at each workload's smallest feasible profile",
        minute_counts_sha256=sha(cache), minute_scaled_rates_sha256=sha(OUT / "minute_scaled_rates.csv"),
        time_alignment="relative-day offsets; not co-observed wall-clock traffic",
        zero_policy="retain zeros; no floor, jitter or clipping", known_window_peaks=True)
    peak30 = None
    for minutes in (30, 60):
        d = scaled.groupby(np.arange(1440)//minutes).max()
        if minutes == 30:
            peak30 = d.copy()
        else:
            assert np.allclose(d, peak30.groupby(np.arange(48)//2).max())
        d.insert(0, "hour", np.arange(len(d))*minutes/60)
        d.insert(0, "round", np.arange(len(d)))
        folder = OUT / f"{minutes}min"
        folder.mkdir(exist_ok=True)
        output = folder / "demand.csv"
        if (folder / "run").exists():
            pd.testing.assert_frame_equal(pd.read_csv(output), d.reset_index(drop=True), check_dtype=False)
        d.to_csv(output, index=False)
        provenance = dict(common, epoch_seconds=minutes*60, rounds=len(d), demand_sha256=sha(output),
                          aggregation="per-workload maximum of scaled one-minute request rates within each window")
        (folder / "provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
        print(f"{minutes}min demand:\n"+d[names].agg(["mean", "max"]).to_string(), flush=True)
    print(OUT)


if __name__ == "__main__":
    main()

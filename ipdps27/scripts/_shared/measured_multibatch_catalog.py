"""Measured seven-workload catalog; no latency clipping or batch preselection."""
from pathlib import Path
import hashlib
import json
import math

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SPECS = {
    "resnet50_image": ("cnn_bench.csv", "resnet50", None, {"time_ms_p95": 100.0}),
    "vgg16_image": ("cnn_bench.csv", "vgg16", None, {"time_ms_p95": 100.0}),
    "vit_base_image": ("vit_base_bench.csv", "vit-base-patch16-224", None, {"time_ms_p95": 300.0}),
    "gpt2_p64_o64": ("gpt2m_streaming_bench.csv", "gpt2-medium", (64, 64), {"ttft_ms_p95": 50.0, "tpot_ms_p95": 20.0}),
    "gpt2_p512_o512": ("gpt2m_streaming_bench.csv", "gpt2-medium", (512, 512), {"ttft_ms_p95": 100.0, "tpot_ms_p95": 20.0}),
    "llama_p1024_o128": ("llama32_3b_streaming_bench.csv", "Llama-3.2-3B", (1024, 128), {"ttft_ms_p95": 180.0, "tpot_ms_p95": 35.0}),
    "llama_p2048_o64": ("llama32_3b_streaming_bench.csv", "Llama-3.2-3B", (2048, 64), {"ttft_ms_p95": 250.0, "tpot_ms_p95": 35.0}),
}


def build_catalog():
    rows, audit = [], []
    for w_idx, (workload, (filename, model, shape, limits)) in enumerate(SPECS.items()):
        raw = pd.read_csv(ROOT / "profile/current" / filename)
        subset = raw[raw.model == model]
        if shape:
            subset = subset[(subset.prompt_len == shape[0]) & (subset.output_tokens == shape[1])]
        for (profile, batch), group in subset.groupby(["mig_profile", "batch"], sort=True):
            columns = ["throughput_rps", *limits]
            numbers = group[columns].apply(pd.to_numeric, errors="coerce")
            valid = (group.status == "ok") & numbers.apply(lambda col: col.map(lambda x: math.isfinite(x) and x > 0)).all(axis=1)
            values = numbers[valid].median()
            accepted = bool(valid.any() and all(values[key] <= limit for key, limit in limits.items()))
            item = dict(workload=workload, profile=profile, batch=int(batch), samples=len(group), valid_samples=int(valid.sum()), accepted=accepted,
                        source_file=filename, source_run_ids=json.dumps(sorted(group.source_run_id.dropna().unique().tolist())),
                        **{key: float(values[key]) for key in columns},
                        slo_limits=json.dumps(limits, sort_keys=True))
            audit.append(item)
            if accepted:
                rows.append(dict(opt_idx=len(rows), w_idx=w_idx, workload=workload,
                                 family="llm" if shape else "vision", batch=int(batch), profile=profile,
                                 profile_size=int(profile[:-1]), mu=float(values.throughput_rps),
                                 source_model=model, source_curve=f"p{shape[0]}/o{shape[1]}" if shape else f"B={int(batch)}"))
        if not any(row["workload"] == workload for row in rows):
            raise ValueError(f"No measured option satisfies confirmed SLO: {workload}")
    return pd.DataFrame(rows), pd.DataFrame(audit)


def provenance():
    return dict(version="multibatch-slo-v1", aggregation="median throughput and median per-run p95 over successful finite-positive measurements",
                specs=SPECS, source_sha256={name: hashlib.sha256((ROOT / "profile/current" / name).read_bytes()).hexdigest()
                                          for name in sorted({spec[0] for spec in SPECS.values()})})


if __name__ == "__main__":
    out = ROOT / "eval/results/multibatch_rerun/20260924/catalog"
    out.mkdir(parents=True, exist_ok=True)
    catalog, audit = build_catalog()
    catalog.to_csv(out / "feasible_options.csv", index=False)
    audit.to_csv(out / "option_audit.csv", index=False)
    (out / "provenance.json").write_text(json.dumps(provenance(), indent=2) + "\n")
    print(catalog.groupby("workload").agg(options=("opt_idx", "size"), batches=("batch", lambda x: sorted(set(x))), profiles=("profile", lambda x: sorted(set(x)))).to_string())

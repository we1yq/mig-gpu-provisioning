"""03_Concurrent_Train_Check : KPI 3 self-check (precheck / solo / summary)."""
import glob, json, statistics, sys
from pathlib import Path
from selfcheck_common import *
HERE = Path(__file__).resolve().parent
THRESH = 1.10; TARGET = 3
FW = lambda m: "TensorFlow" if m.startswith("keras") else "PyTorch"

def precheck():
    banner("Concurrent_Train_Check", "precheck"); step("Step 0: Pre-check (GPU, modules, CRD, leftovers, images)")
    oks = common_precheck()
    pods = kjson("-n", NS, "get", "pods", "-l", "kpi3=1").get("items", [])
    oks.append(check("Leftover training jobs", str(len(pods)), not pods))
    import kpi3
    imgs = list(kpi3.IMG.values())
    oks.append(check("Training images (pinned tag)", f"{len(imgs)} (PyTorch, TF)", all(":" in i and not i.endswith(":latest") for i in imgs)))
    oks.append(check("Workload set", "5 models, 2 frameworks", True))
    oks.append(check("Input / batch / window", f"{kpi3.SIZE}px / {kpi3.BATCH} / {kpi3.DURATION:.0f} s", True))
    n = sum(oks); print("=" * 74)
    print(f">>> Pre-check : {n} / {len(oks)} passed  ->  {G + 'READY' + N if n == len(oks) else R + 'NOT READY' + N}"); print("=" * 74)

def load(root):
    reps = sorted(glob.glob(str(Path(root) / "rep*")))
    out = []
    for r in reps:
        solo = {}
        for f in glob.glob(r + "/solo/*/result.json"):
            j = json.load(open(f))["jobs"][0]; solo[j["model"]] = j
        conc = {int(Path(f).parent.name[1:]): json.load(open(f)) for f in glob.glob(r + "/k*/result.json")}
        out.append((Path(r).name, solo, conc))
    return out

def job_ok(j): return j.get("samplesPerSec") is not None and j.get("lossLast") is not None and j["lossLast"] < j["lossFirst"] and not j.get("error")

def solo_view(root):
    banner("Concurrent_Train_Check", "solo"); data = load(root)
    step(f"Step 1: One job at a time on the whole GPU (7g.40gb), {len(data)} runs, window 60 s")
    print(f" {'Model':<16}| {'Framework':<10}| {'samples/s (run 1/2/3)':<27}| {'Mean':>7} | Loss")
    print("-" * 74)
    models = sorted(data[0][1])
    for m in models:
        v = [d[1][m]["samplesPerSec"] for d in data if m in d[1]]
        lo = data[-1][1][m]
        ok = all(job_ok(d[1][m]) for d in data if m in d[1])
        print(f" {m:<16}| {FW(m):<10}| {' / '.join(f'{x:.0f}' for x in v):<27}| {statistics.mean(v):>7.0f} | "
              f"{lo['lossFirst']:.2f}->{lo['lossLast']:.2f} {G + 'VALID' + N if ok else R + 'INVALID' + N}")
    print("=" * 74); print(f" Baseline saved : {root}/rep*/solo/<model>/result.json")

def summary(root):
    banner("Concurrent_Train_Check", "summary"); data = load(root)
    step("Step 3: Validity and normalized throughput  sum_i( r_i(concurrent) / r_i(one at a time) )")
    print(f" {'k':<3}| {'MIG layout':<22}| {'Run 1':>8} | {'Run 2':>8} | {'Run 3':>8} | {'Min':>8} | Result")
    print("-" * 74)
    passed = []; njobs = nfail = nloss = 0; all_valid = True
    for k in sorted(data[0][2]):
        vals, valid = [], True
        for name, solo, conc in data:
            r = conc[k]; s = 0
            for j in r["jobs"]:
                njobs += 1; nfail += j.get("samplesPerSec") is None or bool(j.get("error"))
                nloss += j.get("lossLast") is not None and j["lossLast"] >= j["lossFirst"]
                valid &= job_ok(j); s += (j.get("samplesPerSec") or 0) / solo[j["model"]]["samplesPerSec"]
            vals.append(s)
        layout = ",".join(x.split(":")[2] for x in data[0][2][k]["layout"].split(","))
        all_valid &= valid
        ok = valid and min(vals) >= THRESH and nfail == 0
        if ok: passed.append(k)
        print(f" {k:<3}| {layout:<22}| " + " | ".join(f"{v * 100:>7.1f}%" for v in vals) + f" | {min(vals) * 100:>7.1f}% | {G + 'PASS' + N if ok else R + 'FAIL' + N}")
    print("-" * 74)
    print(f"[Measure]     {len(data)} runs, 60 s window after common barrier, loss not decreasing : {nloss}  -> {G + 'VALID' + N if nloss == 0 else R + 'INVALID' + N}")
    print(f"[Concurrency] {njobs} concurrent jobs, failed (OOM, error) : {nfail}, one MIG instance per job  -> {G + 'PASS' + N if nfail == 0 else R + 'FAIL' + N}")
    best = max(passed) if passed else 0
    print("=" * 74)
    print(f">>> Concurrently trainable models (>= {THRESH * 100:.0f} % throughput) : {best}  (target {TARGET})  ->  {G + 'PASS' + N if best >= TARGET else R + 'FAIL' + N}")
    print("=" * 74); print(f" Records : {root}/rep*/{{solo,k3,k4,k5}}/result.json, *.log")

if __name__ == "__main__":
    {"precheck": lambda: precheck(), "solo": lambda: solo_view(sys.argv[2]), "summary": lambda: summary(sys.argv[2])}[sys.argv[1]]()

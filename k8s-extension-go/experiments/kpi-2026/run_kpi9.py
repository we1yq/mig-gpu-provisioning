"""Run KPI 9: arms A, B (stock K8s/NVIDIA) and MIGRANT, N requests per model, R repetitions."""
import json, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import burst_sender, kpi9_baseline, kpi9_ours
from kpi_env import GPU_NODE
MODELS = kpi9_baseline.MODELS; ROUTER = kpi9_baseline.ROUTER
RATE = 0.31   # equal demand per model, just under the planner's 1-GPU limit (lambda* = 0.316)

def sh(*a): return subprocess.run(a, text=True, capture_output=True).stdout.strip()
def preset(cfg, expect=None):
    sh("kubectl", "label", "node", GPU_NODE, f"nvidia.com/mig.config={cfg}", "--overwrite")
    for _ in range(120):
        st = sh("kubectl", "get", "node", GPU_NODE, "-o", "jsonpath={.metadata.labels.nvidia\\.com/mig\\.config\\.state}")
        ok = st == "success"
        if ok and expect:
            alloc = json.loads(sh("kubectl", "get", "node", GPU_NODE, "-o", "json"))["status"]["allocatable"]
            ok = all(alloc.get(k) == v for k, v in expect.items())
        if ok: time.sleep(5); return
        time.sleep(5)
    raise TimeoutError(cfg)

def ours(n, out):
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    kpi9_ours.run({m: RATE for m in MODELS}, "ours")
    ready = time.time() - t0
    s = burst_sender.main(ROUTER, n, str(out / "requests.jsonl"), MODELS)
    res = {"arm": "ours", "n": n, "t0Unix": t0, "planAppliedSec": ready, "serveStart": s["wallStartUnix"] - t0,
           "serveOnlySec": s["makespanSec"], "totalSec": s["wallStartUnix"] - t0 + s["makespanSec"],
           "ok": s["ok"], "requests": s["requests"], "perWorkload": s["perWorkload"],
           "routes": json.loads(sh("curl", "-s", ROUTER + "/routes"))["routes"]}
    (out / "result.json").write_text(json.dumps(res, indent=1))
    kpi9_ours.run({}, "clear")
    return res

def main(n, reps, root):
    root = Path(root); root.mkdir(parents=True, exist_ok=True); summary = []
    for r in range(1, reps + 1):
        preset("all-7g.40gb", {"nvidia.com/mig-7g.40gb": "1"})
        kpi9_baseline.main("A", n, root / f"rep{r}" / "A")
        preset("all-balanced", {"nvidia.com/mig-2g.10gb": "1", "nvidia.com/mig-3g.20gb": "1"})
        kpi9_baseline.main("B", n, root / f"rep{r}" / "B")
        preset("all-enabled")
        ours(n, root / f"rep{r}" / "ours")
        row = {"rep": r}
        for arm in ("A", "B", "ours"):
            x = json.loads((root / f"rep{r}" / arm / "result.json").read_text())
            row[arm] = {"totalSec": x["totalSec"], "serveOnlySec": x.get("serveOnlySec"), "ok": x["ok"], "requests": x["requests"]}
        summary.append(row); (root / "summary.json").write_text(json.dumps(summary, indent=1))
        print("REP", json.dumps(row), flush=True)

if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])

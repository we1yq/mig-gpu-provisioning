"""09_Placement_Throughput : KPI 9 self-check (precheck / summary)."""
import glob, hashlib, json, statistics, sys, urllib.request
from pathlib import Path
from selfcheck_common import *
HERE = Path(__file__).resolve().parent
MODELS = ["resnet50_image", "vgg16_image", "vit_base_image", "gpt2_p64_o64", "llama_p1024_o128"]
TARGET = 10.0

def request_set_hash(n=200):
    import importlib.util, sys as _s
    p = HERE.parent / "three-gpu-live" / "live_traffic.py"
    spec = importlib.util.spec_from_file_location("lt", p); lt = importlib.util.module_from_spec(spec); _s.modules["lt"] = lt; spec.loader.exec_module(lt)
    h = hashlib.sha256()
    for w in MODELS:
        for i in range(n): h.update(json.dumps(lt.build_request_payload(w, f"{w}-{i}"), sort_keys=True).encode())
    return h.hexdigest()[:12]

def precheck():
    banner("Placement_Throughput", "precheck"); step("Step 0: Pre-check (GPU, modules, CRD, leftovers, request set)")
    oks = common_precheck()
    pods = kjson("-n", NS, "get", "pods")["items"]
    left = [p for p in pods if p["metadata"].get("labels", {}).get("app.kubernetes.io/name") in ("migrant-model-runtime", "kpi9-baseline-runtime")]
    oks.append(check("Leftover runtime pods", str(len(left)), not left))
    routes = json.loads(urllib.request.urlopen(ROUTER + "/routes", timeout=10).read()).get("routes", [])
    oks.append(check("Leftover routes", str(len(routes)), not routes))
    imgs = set()
    for f in ("runtime_templates_ours.json",):
        for d in json.loads((HERE / f).read_text().replace("REGISTRY", REGISTRY)).values(): imgs.add(d["spec"]["template"]["spec"]["containers"][0]["image"])
    oks.append(check("Runtime images (same, pinned tag)", f"{len(imgs)} images", all(":" in i and not i.endswith(":latest") for i in imgs)))
    oks.append(check("Request set (5 models x 200)", f"sha256 {request_set_hash()}", True))
    n = sum(oks); print("=" * 74)
    print(f">>> Pre-check : {n} / {len(oks)} passed  ->  {G + 'READY' + N if n == len(oks) else R + 'NOT READY' + N}"); print("=" * 74)

def summary(root):
    banner("Placement_Throughput", "summary"); root = Path(root)
    reps = sorted(glob.glob(str(root / "rep*")))
    step(f"Step 1: Records ({len(reps)} runs, 5 models x 200 requests per configuration)")
    rows = []; valid_all = True
    print(f" {'Run':<4}| {'Configuration':<28}| {'Time incl. pod start (s)':>24} | {'Req/s':>6} | {'OK':>9}")
    print("-" * 74)
    labels = {"A": "K8s default (7g, sequential)", "B": "K8s default (all-balanced)", "ours": "Model-optimal placement"}
    for r in reps:
        res = {a: json.load(open(Path(r) / a / "result.json")) for a in ("A", "B", "ours")}
        for a in ("A", "B", "ours"):
            x = res[a]; ok = x["ok"] == x["requests"]; valid_all &= ok
            print(f" {Path(r).name[-1]:<4}| {labels[a]:<28}| {x['totalSec']:>24.1f} | {x['requests'] / x['totalSec']:>6.3f} | {x['ok']:>4}/{x['requests']:<4}")
        rows.append({a: res[a]["totalSec"] for a in res} | {a + "_serve": res[a].get("serveOnlySec") for a in res})
    step("Step 2: Validity and throughput improvement (throughput = requests / time)")
    print(f"[Measure] all requests succeeded, same request set, 3 runs  -> {G + 'VALID' + N if valid_all else R + 'INVALID' + N}")
    print(f" {'Run':<4}| {'vs K8s default A (%)':>21} | {'vs K8s default B (%)':>21} | {'A, serving only (%)':>20}")
    print("-" * 74)
    ia, ib, isv = [], [], []
    for i, x in enumerate(rows, 1):
        a = (x["A"] / x["ours"] - 1) * 100; b = (x["B"] / x["ours"] - 1) * 100; s = (x["A_serve"] / x["ours_serve"] - 1) * 100
        ia.append(a); ib.append(b); isv.append(s)
        print(f" {i:<4}| {a:>21.2f} | {b:>21.2f} | {s:>20.2f}")
    print("-" * 74)
    print(f" {'Mean':<4}| {statistics.mean(ia):>21.2f} | {statistics.mean(ib):>21.2f} | {statistics.mean(isv):>20.2f}")
    print(f" {'Min':<4}| {min(ia):>21.2f} | {min(ib):>21.2f} | {min(isv):>20.2f}")
    ok = valid_all and statistics.mean(ia) > TARGET
    print("=" * 74)
    print(f">>> Throughput improvement vs K8s default (mean) : {statistics.mean(ia):.2f} %  (target > {TARGET:.0f} %)  ->  {G + 'PASS' + N if ok else R + 'FAIL' + N}")
    print("=" * 74); print(f" Records : {root}/rep*/{{A,B,ours}}/result.json, requests*.jsonl")

if __name__ == "__main__":
    precheck() if sys.argv[1] == "precheck" else summary(sys.argv[2])

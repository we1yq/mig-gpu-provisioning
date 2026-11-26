"""Shared helpers for the KPI self-check tools (console style follows the KETI examples)."""
import json, subprocess, time, urllib.request
G, R, Y, C, B, N = "\033[32m", "\033[31m", "\033[33m", "\033[36m", "\033[1m", "\033[0m"
from kpi_env import NS, AGENT, ROUTER, GPU_NODE, NODE_IP, REGISTRY
MODULES = [  # (official module(s), workload, namespace)
    ("분석·매칭 탐색·리사이징 (planner)", "deploy/planner-engine", NS),
    ("CRD 연동 (planner-controller)", "deploy/planner-controller", NS),
    ("제어·실행 (Transition Executor)", "deploy/transition-executor", NS),
    ("제어·실행 (MIG Node Agent)", "ds/mig-node-agent", "or-sim"),
    ("상태 관측 (PhysicalGpuRegistry)", "deploy/cluster-state-manager", NS),
]
CRDS = ["arrivalsnapshots.mig.or-sim.io", "migactionplans.mig.or-sim.io", "physicalgpuregistries.mig.or-sim.io"]

def sh(*a):
    p = subprocess.run(a, text=True, capture_output=True); return p.returncode, p.stdout.strip(), p.stderr.strip()
def kjson(*a):
    rc, out, err = sh("kubectl", *a, "-o", "json"); return json.loads(out) if rc == 0 else {}
def banner(name, mode):
    print("=" * 74); print(f" Program Name : {name} (v1.0.0)   Mode : {mode}"); print("=" * 74)
def step(t): print(f"\n> {t}"); print("-" * 74)
import unicodedata
def dw(t): return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in t)
def pad(t, w): return t + " " * max(0, w - dw(t))
def check(label, value, ok, width=34):
    dots = "." * max(2, width - dw(value))
    print(f"[CHECK] {pad(label, 34)}: {value} {dots} {G + 'OK' + N if ok else R + 'FAIL' + N}"); return ok
def agent_list():
    with urllib.request.urlopen(AGENT + "/list?gpuIndex=0", timeout=60) as r: return json.loads(r.read())
def ready(kind_name, ns):
    d = kjson("-n", ns, "get", kind_name)
    st = d.get("status", {})
    if kind_name.startswith("ds/"): return st.get("numberReady", 0), st.get("desiredNumberScheduled", 0)
    return st.get("readyReplicas", 0) or 0, d.get("spec", {}).get("replicas", 0)
def gpu_info():
    lst = agent_list(); lines = lst.get("nvidiaSmiL", "").splitlines()
    gpus = [l for l in lines if l.startswith("GPU ")]; return gpus, lst.get("migSlots", [])
def common_precheck():
    oks = []
    gpus, slots = gpu_info()
    oks.append(check("GPU (A100)", f"{len(gpus)} x {'A100-PCIE-40GB' if gpus and 'A100' in gpus[0] else '?'}", len(gpus) == 1 and "A100" in gpus[0]))
    oks.append(check("Leftover MIG instances", str(len(slots)), len(slots) == 0))
    for name, obj, ns in MODULES:
        r, d = ready(obj, ns); oks.append(check(name[:30], f"Running {r}/{d}", d > 0 and r == d))
    rc, out, _ = sh("kubectl", "get", "crd", "-o", "name"); have = set(x.split("/")[-1] for x in out.split())
    oks.append(check("CRD registered", f"{sum(c in have for c in CRDS)} / {len(CRDS)}", all(c in have for c in CRDS)))
    return oks

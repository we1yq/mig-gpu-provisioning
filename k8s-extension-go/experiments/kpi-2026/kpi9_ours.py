"""KPI 9 'ours' arm: drive the unchanged MIGRANT control plane on one GPU.

apply  RATES_JSON : create ArrivalSnapshot -> wait plan -> approve -> wait terminal
clear             : zero-demand snapshot (tears runtimes down)
"""
import json, sys, time, importlib.util
from pathlib import Path
HERE = Path(__file__).resolve().parent
LR = HERE.parent / "three-gpu-live" / "live_runner.py"
spec = importlib.util.spec_from_file_location("lr", LR); lr = importlib.util.module_from_spec(spec); sys.modules["lr"] = lr; spec.loader.exec_module(lr)
from kpi_env import NS, GPU_NODE
NODES = [GPU_NODE]

def run(target, tag, source=None):
    kube = lr.Kubectl(NS)
    zero = {w: 0.0 for w in lr.WORKLOAD_KEYS}
    tgt = {**zero, **target}
    name = f"kpi9-{tag}-{int(time.time())}"
    snap = lr.build_arrival_snapshot(name, 1, source or zero, tgt, namespace=NS, placement_nodes=NODES,
                                     stage3_variant="slicewise", conservative_3g_mu=True)
    snap["metadata"]["labels"]["experiment.or-sim.io/name"] = "kpi-2026"
    snap["spec"]["source"] = "kpi-2026"; snap["spec"]["triggerReason"] = f"kpi9-{tag}"
    out = HERE / "runs" / name; out.mkdir(parents=True, exist_ok=True)
    (out / "arrival_snapshot.json").write_text(json.dumps(snap, indent=1))
    kube.apply(snap); plan_name = "plan-" + name
    t0 = time.time()
    plan = lr.wait_for_plan(kube, plan_name, timeout=1800)
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    ph = plan.get("status", {}).get("phase"); print("plan phase", ph, plan.get("status", {}).get("message", "")[:300], flush=True)
    if ph != "Planned": raise SystemExit(1)
    kube.approve(plan_name)
    term = lr.wait_for_plan(kube, plan_name, timeout=1800, accept_planned=False)
    (out / "terminal_plan.json").write_text(json.dumps(term, indent=1))
    print("terminal", term.get("status", {}).get("phase"), round(time.time() - t0, 1), "s", flush=True)
    print(out)

if __name__ == "__main__":
    if sys.argv[1] == "apply": run(json.loads(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "ours")
    elif sys.argv[1] == "clear": run({}, "clear")

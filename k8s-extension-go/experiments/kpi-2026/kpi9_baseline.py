"""KPI 9 baselines on the stock Kubernetes / NVIDIA GPU-operator stack.

Runtime pods use the same images and runtime code as the MIGRANT arm, but are
plain Deployments requesting standard `nvidia.com/mig-<profile>` resources from
the NVIDIA device plugin, placed by the default kube-scheduler.  Each model's
pod is treated as a job: once its fixed request set is done it is deleted.

  A  : preset all-7g.40gb  -> one model at a time owns the whole GPU (sequential)
  B  : preset all-balanced -> all pods submitted at once in a fixed order; each asks
       for the smallest MIG profile that fits the model; pending pods wait.
usage: kpi9_baseline.py {A|B} N OUTDIR
"""
import csv, json, subprocess, sys, time, threading, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import burst_sender
from kpi_env import NS, ROUTER, NODE_IP, GPU_NODE, REGISTRY
MODELS = ["resnet50_image", "vgg16_image", "vit_base_image", "gpt2_p64_o64", "llama_p1024_o128"]
SMALLEST = {"resnet50_image": "1g.5gb", "vgg16_image": "1g.5gb", "vit_base_image": "1g.5gb",
            "gpt2_p64_o64": "1g.5gb", "llama_p1024_o128": "2g.10gb"}
CAT = HERE.parent / "three-gpu-live" / "catalog_newest_v3.csv"
TEMPLATES = json.loads((HERE / "runtime_templates_ours.json").read_text().replace("REGISTRY", REGISTRY).replace("gpu-node", GPU_NODE))

def best_batch(model, profile):
    best = None
    for r in csv.DictReader(open(CAT)):
        if r["workload"] == model and r["profile"] == profile and (best is None or float(r["mu"]) > best[1]):
            best = (int(r["batch"]), float(r["mu"]))
    return best[0]

def kubectl(*a, inp=None):
    p = subprocess.run(["kubectl", "-n", NS, *a], input=inp, text=True, capture_output=True)
    if p.returncode: raise RuntimeError(p.stderr)
    return p.stdout

def template(model):
    for d in TEMPLATES.values():
        if d["metadata"]["labels"]["migrant.io/model"] == model: return json.loads(json.dumps(d))
    raise KeyError(model)

def deployment(model, mig, port, tag):
    d = template(model); prof = mig.split(".")[0]; batch = best_batch(model, prof)
    name = f"kpi9{tag}-{model.replace('_', '-')}"
    labels = {"app.kubernetes.io/name": "kpi9-baseline-runtime", "kpi9/model": model, "kpi9/arm": tag}
    meta = {"name": name, "namespace": NS, "labels": labels}
    spec = d["spec"]; spec["selector"] = {"matchLabels": labels}; spec["template"]["metadata"] = {"labels": labels}
    c = spec["template"]["spec"]["containers"][0]
    res = {f"nvidia.com/mig-{mig}": "1"}; c["resources"] = {"limits": res, "requests": res}
    c["args"] = [f"--addr=:{port}"]; c["ports"] = [{"containerPort": port, "protocol": "TCP"}]
    c["readinessProbe"]["httpGet"]["port"] = port
    drop = {"OR_SIM_SLOT_RESOURCE", "OR_SIM_DEVICE_RESOURCE", "OR_SIM_EXPECTED_MIG_UUID", "OR_SIM_RUNTIME_ID", "BATCH_SIZE", "OR_SIM_PROFILE", "OR_SIM_GPU"}
    c["env"] = [e for e in c["env"] if e["name"] not in drop] + [
        {"name": "BATCH_SIZE", "value": str(batch)}, {"name": "OR_SIM_PROFILE", "value": prof},
        {"name": "OR_SIM_RUNTIME_ID", "value": name}, {"name": "OR_SIM_GPU", "value": f"{GPU_NODE}-gpu0"}]
    body = {"apiVersion": "apps/v1", "kind": "Deployment", "metadata": meta,
            "spec": {"replicas": 1, "selector": spec["selector"], "template": spec["template"]}}
    route = {"model": model, "runtimeModel": d["metadata"]["labels"]["migrant.io/runtime-model"], "runtimeId": name,
             "endpoint": f"http://{NODE_IP}:{port}", "weight": 1.0, "capacity": 1.0, "profile": prof,
             "batchSize": batch, "gpu": f"{GPU_NODE}-gpu0", "active": True, "acceptingNew": True}
    return name, body, route, batch

def post(path, obj, method="POST"):
    req = urllib.request.Request(ROUTER + path, json.dumps(obj).encode() if obj is not None else None,
                                 {"content-type": "application/json"}, method=method)
    with urllib.request.urlopen(req, timeout=30) as r: return r.read()

def wait_ready(name, timeout=1200):
    t = time.time()
    while time.time() - t < timeout:
        out = kubectl("get", "pods", "-l", f"app.kubernetes.io/name=kpi9-baseline-runtime", "-o", "json")
        for p in json.loads(out)["items"]:
            if p["metadata"]["name"].startswith(name) and any(c.get("ready") for c in p["status"].get("containerStatuses", [])):
                return time.time()
        time.sleep(1)
    raise TimeoutError(name)

def run_model(model, mig, port, tag, n, out, events, t0):
    name, body, route, batch = deployment(model, mig, port, tag)
    ev = {"model": model, "mig": mig, "batch": batch, "applied": time.time() - t0}
    kubectl("apply", "-f", "-", inp=json.dumps(body))
    ev["ready"] = wait_ready(name) - t0
    post("/control/routes", route)
    s = burst_sender.main(ROUTER, n, str(out / f"requests_{model}.jsonl"), [model])
    ev["serveStart"] = s["wallStartUnix"] - t0; ev["serveEnd"] = ev["serveStart"] + s["makespanSec"]
    ev["ok"] = s["ok"]; ev["requests"] = s["requests"]
    try: post(f"/control/routes?model={model}&runtimeId={name}", None, "DELETE")
    except Exception as e: ev["routeDeleteError"] = str(e)
    kubectl("delete", "deployment", name, "--wait=true")
    subprocess.run(["kubectl", "-n", NS, "wait", "--for=delete", "pod", "-l", f"kpi9/model={model}", "--timeout=300s"], capture_output=True)
    ev["deleted"] = time.time() - t0
    events.append(ev); print(json.dumps(ev), flush=True)

def main(arm, n, outdir):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True); events = []; t0 = time.time()
    if arm == "A":
        for i, m in enumerate(MODELS): run_model(m, "7g.40gb", 10781 + i, "a", n, out, events, t0)
    else:
        ths = [threading.Thread(target=run_model, args=(m, SMALLEST[m], 10781 + i, "b", n, out, events, t0)) for i, m in enumerate(MODELS)]
        for t in ths: t.start(); time.sleep(0.5)   # fixed submission order
        for t in ths: t.join()
    res = {"arm": arm, "n": n, "t0Unix": t0, "events": events,
           "totalSec": max(e["serveEnd"] for e in events),
           "serveOnlySec": sum(e["serveEnd"] - e["serveStart"] for e in events) if arm == "A" else None,
           "ok": sum(e["ok"] for e in events), "requests": sum(e["requests"] for e in events)}
    (out / "result.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k != "events"}))

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])

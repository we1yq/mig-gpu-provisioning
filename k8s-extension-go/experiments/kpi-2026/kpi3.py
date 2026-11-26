"""KPI 3: number of models that can be trained concurrently on one A100.

Definition (Y1 plan): concurrent processing keeps >= 110% of the throughput of
processing each training job one at a time.  Partitions are created by the
MIGRANT mig-node-agent and handed to pods as exact per-MIG-UUID resources by the
MIGRANT slot-device-plugin; jobs are ordinary Kubernetes Jobs.

  solo  MODEL            : whole GPU (7g) for one job
  conc  LAYOUT MODELS    : e.g. "0:2:2g,2:2:2g,4:4:3g" "vgg11,resnet18,keras_resnet"
"""
import json, subprocess, sys, time, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent
from kpi_env import NS, AGENT, GPU_NODE, REGISTRY
IMG = {"torch": f"{REGISTRY}/kpi-train-torch:20261124d", "tf": f"{REGISTRY}/kpi-train-tf:20261124d"}
import os
STEPS = int(os.environ.get("KPI3_STEPS", "1500")); BATCH = int(os.environ.get("KPI3_BATCH", "64"))
SIZE = int(os.environ.get("KPI3_SIZE", "128")); DURATION = float(os.environ.get("KPI3_DURATION", "60"))   # time-window measurement

def agent(path):
    req = urllib.request.Request(AGENT + path, b"{}", {"content-type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=300) as r: return json.loads(r.read())
def kubectl(*a, inp=None):
    p = subprocess.run(["kubectl", "-n", NS, *a], input=inp, text=True, capture_output=True)
    if p.returncode: raise RuntimeError(p.stderr)
    return p.stdout

def layout(spec):
    c = agent("/clear?gpuIndex=0")
    if not c.get("success"): raise RuntimeError(c)
    r = agent(f"/apply-slots?gpuIndex=0&create={spec}")
    if not r.get("success"): raise RuntimeError(r)
    lst = json.loads(urllib.request.urlopen(AGENT + "/list?gpuIndex=0", timeout=60).read())
    slots = sorted(lst["migSlots"], key=lambda s: s["slotStart"])
    agent("/refresh-cdi?gpuIndex=0")
    for s_ in slots:   # CDI spec must contain every new MIG device before pods can start
        for _ in range(60):
            try:
                urllib.request.urlopen(AGENT + "/cdi-ready?migUuid=" + s_["migDeviceUuid"], timeout=30); break
            except Exception: time.sleep(2)
    for _ in range(60):   # wait until kubelet advertises every slot resource
        alloc = json.loads(subprocess.run(["kubectl", "get", "node", GPU_NODE, "-o", "json"], text=True, capture_output=True).stdout)["status"]["allocatable"]
        if all(alloc.get("or-sim.io/mig-" + s["migDeviceUuid"][4:]) == "1" for s in slots): break
        time.sleep(2)
    return slots, lst["nvidiaSmiL"]

def job(name, model, uuid, start_at):
    fw = "tf" if model.startswith("keras") else "torch"
    res = {"or-sim.io/mig-" + uuid[4:]: "1"}
    return {"apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": name, "namespace": NS, "labels": {"kpi3": "1"}},
            "spec": {"backoffLimit": 0, "template": {"metadata": {"labels": {"kpi3": "1", "kpi3/job": name}}, "spec": {
                "restartPolicy": "Never", "runtimeClassName": "nvidia", "nodeSelector": {"kubernetes.io/hostname": GPU_NODE},
                "tolerations": [{"operator": "Exists"}],
                "containers": [{"name": "train", "image": IMG[fw], "imagePullPolicy": "IfNotPresent",
                                "args": ["--model", model, "--batch", str(BATCH), "--steps", str(STEPS), "--start-at", str(start_at),
                                         "--size", str(SIZE), "--duration", str(DURATION)],
                                "resources": {"limits": res, "requests": res}}]}}}}

def run(tag, spec, models, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    kubectl("delete", "job", "-l", "kpi3=1", "--wait=true")
    slots, smi = layout(spec)
    (out / "nvidia_smi_L.txt").write_text(smi)
    assert len(slots) == len(models), (slots, models)
    start_at = time.time() + float(__import__("os").environ.get("KPI3_BARRIER", "120"))   # common barrier after image start + data load + warmup
    names = []
    for i, (s, m) in enumerate(zip(slots, models)):
        n = f"kpi3-{tag}-{i}-{m}".replace("_", "-").lower()[:60].rstrip("-"); names.append((n, m, s))
        kubectl("apply", "-f", "-", inp=json.dumps(job(n, m, s["migDeviceUuid"], start_at)))
    done = []
    for n, m, s in names:
        for _ in range(1800):   # until Complete or Failed
            st = json.loads(kubectl("get", f"job/{n}", "-o", "json")).get("status", {})
            if st.get("succeeded") or st.get("failed"): break
            time.sleep(2)
        logs = kubectl("logs", f"job/{n}")
        (out / f"{n}.log").write_text(logs)
        d = [json.loads(l) for l in logs.splitlines() if l.startswith("{")]
        fin = [x for x in d if x.get("event") == "done"]
        bar = [x for x in d if x.get("event") == "barrier"]
        done.append({"job": n, "model": m, "slot": f"{s['slotStart']}-{s['slotEnd']}-{s['profile']}", "migUuid": s["migDeviceUuid"],
                     "barrierWaitSec": bar[0]["waitSec"] if bar else None, **(fin[0] if fin else {"error": logs[-500:]})})
    kubectl("delete", "job", "-l", "kpi3=1", "--wait=true")
    res = {"tag": tag, "layout": spec, "models": models, "barrierUnix": start_at, "jobs": done}
    if all("trainSec" in j for j in done):
        res["makespanSec"] = max(j["endUnix"] for j in done) - min(j["startUnix"] for j in done)
        res["samples"] = sum(j["samples"] for j in done)
        res["aggSamplesPerSec"] = res["samples"] / res["makespanSec"]
    (out / "result.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k != "jobs"}), flush=True)
    return res

if __name__ == "__main__":
    if sys.argv[1] == "solo": run(f"solo-{sys.argv[2]}", "0:8:7g", [sys.argv[2]], sys.argv[3])
    else: run(sys.argv[2], sys.argv[3], sys.argv[4].split(","), sys.argv[5])

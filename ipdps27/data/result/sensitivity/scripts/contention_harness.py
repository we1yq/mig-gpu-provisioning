#!/usr/bin/env python3
"""Same-GPU contention experiments on node1 (follow-up to the E1 capacity calibration).

Questions (see README.md):
  lock     ViT 1g alone on node1-gpu1, SM clock locked with nvidia-smi -lgc:
           does a lower clock alone reproduce the ~0.91 delivered/profiled seen
           in calibration?  b16 and b1.
  neighbor ViT 1g b16/b1 (target, slot 6) on node1-gpu1 with the calibration
           layout 1g@0-3 + 2g@4 + 1g@6, neighbours idle / LLM / large-batch
           vision / the calibration mix.
  layout   target at slot 6, every other slice saturated with ViT b16:
           1g x6 | 2g x3 | 4g + 2g.
  resnet   resnet50 1g b1 on node1-gpu0 slot 6 (CPU pool entry 14,70, the core
           that ran at ~1.9 GHz in E1) at partial (Poisson) and saturating load,
           pinned to the physical core (14,70) or one logical CPU (14).

Runtimes are the live fast3 images, deployed as pods built from the
transition-executor's deployment template (profile/newest_v3/
executor_deployments.json) with the executor's host-port and CPU-pool rules
(port = pool[gpu*7 + slot], CPU set = runtime-cpu-pool entry gpu*8 + slot).
Requests go straight to each runtime like profile/newest_v3: vision with two
requests in flight (one request = one full batch), LLM back to back.  Each
window drives the selected runtimes for WINDOW_S seconds; rates use
completions in [SKIP_S, WINDOW_S).

While the harness runs, dcgmi dmon (SM clock, power, energy, clock-event
reasons, temperature) samples every GPU on node1 and node2 every 250 ms, and
turbostat samples the runtime CPU pool on node1 every second.

Usage: contention_harness.py [--parts lock,neighbor,layout,resnet] [--reps 3]
Writes cluster_results/<utc>-contention/.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TEMPLATES = ROOT / "profile" / "newest_v3" / "executor_deployments.json"
NS = "or-sim"
LABEL = "or-sim-contention"
NODE_IPS = {"node1": "203.0.113.11", "node2": "203.0.113.12"}
AGENT_PODS = {}  # node -> mig-node-agent pod, filled at start
PORT_POOL = [p for p in range(10681, 10721) if p not in (10684, 10690)]
PLACEMENT = {"1g": 1, "2g": 2, "3g": 4, "4g": 4, "7g": 8}
SLOT_END = {"1g": 1, "2g": 2, "3g": 4, "4g": 4, "7g": 7}
IMAGES = {
    "vision": "localhost:10690/migrant-model-runtime:torchvision-fast3-20260930",
    "gpt2": "localhost:10690/migrant-model-runtime:gpt2-medium-fast3-20260930",
    "llama": "localhost:10690/migrant-model-runtime:llama32-3b-fast3-20260930",
}
LLM_SHAPES = {  # same as live_traffic_20260926._LLM_SPECS
    "gpt2_p64_o64": ("gpt2", 64, 64),
    "gpt2_p512_o512": ("gpt2", 512, 512),
    "llama_p1024_o128": ("llama", 1024, 128),
    "llama_p2048_o64": ("llama", 2048, 64),
}
WINDOW_S, SKIP_S, GAP_S = 45.0, 10.0, 3.0
VISION_IN_FLIGHT = 2
TURBOSTAT = {"node1": "/usr/lib/linux-tools/5.15.0-185-generic/turbostat",
             "node2": "/usr/lib/linux-tools/5.15.0-119-generic/turbostat"}
TURBO_CPUS = {"node1": "2-36,58-92", "node2": "2-20,34-52"}
CLOCK_LOCKS = [None, 1365, 1335, 1305]  # None = default (no lock, max 1410 MHz)

SAMPLE_FIELDS = ["window", "runtime", "role", "sent", "completed", "runtimeLatencyMs", "inferQueueMs", "batchSize", "error"]
WINDOW_FIELDS = ["window", "part", "condition", "layout", "clock_lock", "target", "target_batch", "driven", "rep", "t0", "t1",
                 "extra"]


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def kubectl(args: list[str], input_text: str | None = None, check: bool = True, timeout: float = 300) -> str:
    proc = subprocess.run(["kubectl", *args], input=input_text, text=True, capture_output=True, timeout=timeout)
    if check and proc.returncode != 0:
        raise RuntimeError(f"kubectl {' '.join(args[:3])}: {proc.stderr.strip() or proc.stdout.strip()}")
    return proc.stdout


def agent_pod(node: str) -> str:
    names = kubectl(["get", "pod", "-n", NS, "--field-selector", f"spec.nodeName={node},status.phase=Running", "-o",
                     "jsonpath={.items[*].metadata.name}"]).split()
    return next(n for n in names if n.startswith("mig-node-agent-"))


def host(node: str, script: str, check: bool = True, timeout: float = 120) -> str:
    return kubectl(["exec", "-n", NS, AGENT_PODS[node], "--", "chroot", "/host", "sh", "-c", script], check=check, timeout=timeout)


def post_json(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"content-type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def get_json(url: str, timeout: float) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def family(workload: str) -> str:
    return LLM_SHAPES[workload][0] if workload in LLM_SHAPES else "vision"


# ---------------------------------------------------------------- deployment

@dataclass
class Slot:
    start: int
    profile: str
    workload: str
    batch: int = 1
    role: str = "neighbor"  # target | neighbor
    cpu_set: str | None = None  # override of the CPU-pool entry
    node: str = "node1"
    # filled at deploy time
    gpu: int = -1
    port: int = 0
    mig_uuid: str = ""
    health: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        node = "" if self.node == "node1" else self.node.split("-")[0] + "-"  # node1 names kept as in the 10-06 runs
        return f"ctn-{node}g{self.gpu}-s{self.start}-{self.profile}-{self.workload.split('_')[0]}"

    def url(self, node: str | None = None) -> str:
        return f"http://{NODE_IPS[node or self.node]}:{self.port}"


class Node:
    def __init__(self, node: str = "node1"):
        self.node = node
        self.ip = NODE_IPS[node]
        ann = json.loads(kubectl(["get", "node", node, "-o", "json"]))["metadata"]["annotations"]
        self.cpu_pool = [e.strip() for e in ann.get("mig.or-sim.io/runtime-cpu-pool", "").split(";") if e.strip()]
        self.frontend = ann.get("mig.or-sim.io/runtime-frontend-cpus", "")
        self.exclude = ann.get("mig.or-sim.io/runtime-cpu-exclude", "")
        self.templates = json.loads(TEMPLATES.read_text())
        self.deployed: dict[int, list[Slot]] = {}

    def agent(self, path: str, gpu: int, payload: dict, timeout: float = 180) -> dict:
        return post_json(f"http://{self.ip}:10684/{path}?gpuIndex={gpu}", payload, timeout)

    def template(self, gpu: int, workload: str, profile: str) -> dict:
        def env(t, n):
            return next((e.get("value") for e in t["spec"]["template"]["spec"]["containers"][0]["env"] if e["name"] == n), None)
        for t in self.templates:
            if env(t, "OR_SIM_GPU") == f"{self.node}-gpu{gpu}" and env(t, "OR_SIM_WORKLOAD") == workload and env(t, "OR_SIM_PROFILE") == profile:
                return json.loads(json.dumps(t["spec"]["template"]))
        raise KeyError((gpu, workload, profile))

    def teardown(self, gpu: int) -> None:
        for s in self.deployed.pop(gpu, []):
            kubectl(["delete", "pod", "-n", NS, s.name, "--ignore-not-found=true", "--wait=false"], check=False)
        kubectl(["delete", "pod", "-n", NS, "-l", f"app.kubernetes.io/name={LABEL},or-sim.io/contention-gpu={self.node}-g{gpu}",
                 "--ignore-not-found=true", "--wait=true", "--timeout=120s"], check=False)
        self.agent("clear", gpu, {})
        try:
            self.agent("refresh-cdi", gpu, {}, 120)
        except Exception:
            pass  # empty MIG state can make nvidia-ctk emit an invalid CDI spec; harmless

    def deploy(self, gpu: int, slots: list[Slot]) -> list[Slot]:
        self.teardown(gpu)
        spec = ",".join(f"{s.start}:{PLACEMENT[s.profile]}:{s.profile}" for s in slots)
        res = self.agent("apply-slots", gpu, {"create": spec})
        if not res.get("success", True) and not res.get("migSlots"):
            raise RuntimeError(f"apply-slots {spec}: {res}")
        self.agent("refresh-cdi", gpu, {}, 120)
        by_start = {int(m["slotStart"]): m for m in res.get("migSlots", [])}
        for s in slots:
            m = by_start.get(s.start)
            if not m or m.get("profile") != s.profile:
                raise RuntimeError(f"slot {s.start} {s.profile} not created: {res.get('migSlots')}")
            s.gpu, s.mig_uuid, s.node = gpu, str(m["migDeviceUuid"]), self.node
            s.port = PORT_POOL[gpu * 7 + s.start]
            self._create_pod(s)
        self.deployed[gpu] = slots
        self._wait_ready(slots)
        return slots

    def _create_pod(self, s: Slot) -> None:
        tmpl = self.template(s.gpu, s.workload, s.profile)
        device = "or-sim.io/mig-" + s.mig_uuid.lower().removeprefix("mig-")
        spec = json.loads(json.dumps(tmpl["spec"]).replace("__DEVICE__", device).replace("__UUID__", s.mig_uuid))
        c = spec["containers"][0]
        c["image"] = IMAGES[family(s.workload)]
        c["args"] = [f"--addr=:{s.port}"]
        c["ports"] = [{"containerPort": s.port}]
        c["readinessProbe"]["httpGet"]["port"] = s.port
        cpu = s.cpu_set if s.cpu_set is not None else self.cpu_pool[s.gpu * 8 + s.start]
        slot_res = f"or-sim.io/{self.node}-gpu{s.gpu}-s{s.start}-{s.start + SLOT_END[s.profile]}-{s.profile}"
        rid = f"ctn-{s.workload.replace('_', '-')}-{self.node}-gpu{s.gpu}-s{s.start}-{s.profile}"
        sets = {"OR_SIM_CPU_SET": cpu, "OR_SIM_SLOT_RESOURCE": slot_res, "OR_SIM_RUNTIME_ID": rid,
                "BATCH_SIZE": str(s.batch), "OR_SIM_FRONTEND_CPU_SET": self.frontend}
        if self.exclude:
            sets["OR_SIM_CPU_EXCLUDE"] = self.exclude
        names = {e["name"] for e in c["env"]}
        for e in c["env"]:
            if e["name"] in sets:
                e["value"] = sets[e["name"]]
        c["env"] += [{"name": k, "value": v} for k, v in sets.items() if k not in names]
        spec["restartPolicy"] = "Never"
        pod = {"apiVersion": "v1", "kind": "Pod",
               "metadata": {"name": s.name, "namespace": NS,
                            "labels": {"app.kubernetes.io/name": LABEL, "or-sim.io/contention-gpu": f"{self.node}-g{s.gpu}"}},
               "spec": spec}
        deadline = time.time() + 240
        while True:
            alloc = json.loads(kubectl(["get", "node", self.node, "-o", "json"]))["status"]["allocatable"]
            if int(alloc.get(device, "0")) >= 1:
                break
            if time.time() > deadline:
                raise RuntimeError(f"{device} not allocatable")
            time.sleep(2)
        kubectl(["create", "-f", "-"], input_text=json.dumps(pod))

    def _wait_ready(self, slots: list[Slot], timeout: float = 900) -> None:
        deadline = time.time() + timeout
        pending = list(slots)
        while pending and time.time() < deadline:
            for s in list(pending):
                p = json.loads(kubectl(["get", "pod", "-n", NS, s.name, "-o", "json"]))
                st = p.get("status", {})
                if st.get("phase") in ("Failed", "Succeeded"):
                    raise RuntimeError(f"{s.name} ended: {st.get('phase')}")
                if any(c.get("type") == "Ready" and c.get("status") == "True" for c in st.get("conditions", [])):
                    s.health = get_json(s.url(self.node) + "/healthz", 10)
                    if s.health.get("expectedMigUuid") and s.health.get("expectedMigUuid") != s.mig_uuid:
                        raise RuntimeError(f"{s.name}: runtime reports MIG {s.health.get('expectedMigUuid')}")
                    log(f"ready {s.name} port={s.port} cpu={s.health.get('cpuAffinity')} "
                        f"load={s.health.get('loadTimings', {}).get('totalLoadSec')}")
                    pending.remove(s)
            time.sleep(2)
        if pending:
            raise RuntimeError(f"not ready: {[s.name for s in pending]}")
        for s in slots:
            if family(s.workload) == "vision":
                post_json(s.url(self.node) + "/control/batch", {"batchSize": s.batch}, 120)


# ---------------------------------------------------------------- traffic

def payload(s: Slot) -> dict:
    if s.workload in LLM_SHAPES:
        model, p, o = LLM_SHAPES[s.workload]
        return {"benchmark": True, "model": model, "workload": s.workload, "request_class": f"p{p}/o{o}", "batch": 1,
                "logicalRequestCount": 1, "prompt_len": p, "output_tokens": o, "max_tokens": o, "prompt": "hello"}
    return {"benchmark": True, "batch": s.batch}


class Driver:
    """Closed loop (in_flight senders back to back) or Poisson open loop (rate req/s)."""

    def __init__(self, s: Slot, rows: list, lock: threading.Lock, window: str, rate: float | None = None, seed: int = 0):
        self.s, self.rows, self.lock, self.window, self.rate = s, rows, lock, window, rate
        self.stop = threading.Event()
        self.url = s.url() + "/infer"
        self.body = payload(s)
        self.timeout = 900 if s.workload in LLM_SHAPES else 120
        self.rng = random.Random(seed)
        self.threads: list[threading.Thread] = []
        self.pool: ThreadPoolExecutor | None = None

    def _one(self) -> None:
        sent = time.time()
        row = {"window": self.window, "runtime": self.s.name, "role": self.s.role, "sent": f"{sent:.6f}"}
        try:
            r = post_json(self.url, self.body, self.timeout)
            row.update({"runtimeLatencyMs": r.get("runtimeLatencyMs", r.get("latencyMs")), "inferQueueMs": r.get("inferQueueMs"),
                        "batchSize": r.get("batchSize", self.body.get("batch")), "error": ""})
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:200]
        row["completed"] = f"{time.time():.6f}"
        with self.lock:
            self.rows.append(row)

    def _closed(self) -> None:
        while not self.stop.is_set():
            self._one()

    def _poisson(self) -> None:
        nxt = time.time()
        while not self.stop.is_set():
            nxt += self.rng.expovariate(self.rate)
            d = nxt - time.time()
            if d > 0:
                time.sleep(d)
            self.pool.submit(self._one)

    def start(self) -> None:
        if self.rate:
            self.pool = ThreadPoolExecutor(max_workers=64)
            self.threads = [threading.Thread(target=self._poisson, daemon=True)]
        else:
            n = 1 if self.s.workload in LLM_SHAPES else VISION_IN_FLIGHT
            self.threads = [threading.Thread(target=self._closed, daemon=True) for _ in range(n)]
        for t in self.threads:
            t.start()

    def finish(self) -> None:
        self.stop.set()
        for t in self.threads:
            t.join(timeout=self.timeout)
        if self.pool:
            self.pool.shutdown(wait=True)


class Recorder:
    def __init__(self, out: Path):
        self.out = out
        self.n = 0
        self.samples = (out / "samples.csv").open("w", newline="")
        self.sw = csv.DictWriter(self.samples, fieldnames=SAMPLE_FIELDS)
        self.sw.writeheader()
        self.windows = (out / "windows.csv").open("w", newline="")
        self.ww = csv.DictWriter(self.windows, fieldnames=WINDOW_FIELDS)
        self.ww.writeheader()
        self.summary = (out / "window_summary.csv").open("w", newline="")
        self.sumw = None

    def window(self, part: str, condition: str, layout: str, target: Slot, driven: list[Slot], rep: int,
               clock_lock=None, rates: dict | None = None, extra: str = "") -> None:
        self.n += 1
        wid = f"w{self.n:03d}"
        rows: list[dict] = []
        lock = threading.Lock()
        drivers = [Driver(s, rows, lock, wid, (rates or {}).get(s.name), seed=self.n * 100 + i) for i, s in enumerate(driven)]
        t0 = time.time()
        for d in drivers:
            d.start()
        time.sleep(WINDOW_S)
        t1 = time.time()
        for d in drivers:
            d.stop.set()
        for d in drivers:
            d.finish()
        self.sw.writerows(rows)
        self.samples.flush()
        self.ww.writerow({"window": wid, "part": part, "condition": condition, "layout": layout,
                          "clock_lock": clock_lock or "", "target": target.name, "target_batch": target.batch,
                          "driven": ";".join(s.name for s in driven), "rep": rep, "t0": f"{t0:.3f}", "t1": f"{t1:.3f}",
                          "extra": extra})
        self.windows.flush()
        summ = []
        for s in driven:
            ok = sorted((float(r["completed"]), r) for r in rows if r["runtime"] == s.name and not r["error"]
                        and t0 + SKIP_S <= float(r["completed"]) < t0 + WINDOW_S)
            err = sum(1 for r in rows if r["runtime"] == s.name and r["error"])
            if s.workload in LLM_SHAPES:
                gaps = [b - a for (a, _), (b, _) in zip(ok, ok[1:])]
                rate = 1.0 / statistics.median(gaps) if gaps else 0.0
            else:
                rate = s.batch * len(ok) / (WINDOW_S - SKIP_S)
            lat = [float(r["runtimeLatencyMs"]) for _, r in ok if r.get("runtimeLatencyMs") not in (None, "")]
            q = [float(r["inferQueueMs"]) for _, r in ok if r.get("inferQueueMs") not in (None, "")]
            summ.append({"window": wid, "part": part, "condition": condition, "layout": layout, "clock_lock": clock_lock or "",
                         "rep": rep, "runtime": s.name, "role": s.role, "workload": s.workload, "profile": s.profile,
                         "batch": s.batch, "offered_rps": (rates or {}).get(s.name, ""), "completed": len(ok), "errors": err,
                         "rate": round(rate, 4), "gpu_ms_median": round(statistics.median(lat), 3) if lat else "",
                         "gpu_ms_p10": round(sorted(lat)[len(lat) // 10], 3) if lat else "",
                         "gpu_ms_p90": round(sorted(lat)[9 * len(lat) // 10], 3) if lat else "",
                         "queue_ms_median": round(statistics.median(q), 3) if q else "", "extra": extra})
        if self.sumw is None:
            self.sumw = csv.DictWriter(self.summary, fieldnames=list(summ[0].keys()))
            self.sumw.writeheader()
        self.sumw.writerows(summ)
        self.summary.flush()
        tgt = next((x for x in summ if x["runtime"] == target.name), None)
        log(f"{wid} {part}/{condition}/{layout} lock={clock_lock} b{target.batch} rep{rep} {extra}: "
            + (f"target rate={tgt['rate']} gpu_ms={tgt['gpu_ms_median']} err={tgt['errors']}" if tgt else "")
            + f" | {len(driven)} driven")
        time.sleep(GAP_S)


# ---------------------------------------------------------------- host samplers

class Samplers:
    def __init__(self, out: Path, nodes=("node1", "node2"), turbostat=("node1",)):
        self.out, self.nodes, self.turbo = out, nodes, turbostat
        self.procs: list[subprocess.Popen] = []

    def _bg(self, node: str, script: str, path: Path) -> None:
        f = path.open("w")
        self.procs.append(subprocess.Popen(["kubectl", "exec", "-n", NS, AGENT_PODS[node], "--", "chroot", "/host", "sh", "-c", script],
                                           stdout=f, stderr=subprocess.STDOUT))

    def start(self) -> None:
        stamp = 'while IFS= read -r l; do echo "$(date +%s.%N) $l"; done'
        for node in self.nodes:
            (self.out / f"dcgm_discovery_{node}.txt").write_text(host(node, "dcgmi discovery -l; nvidia-smi -L; "
                                                                      "nvidia-smi --query-gpu=index,pci.bus_id,uuid --format=csv", check=False))
            self._bg(node, f"dcgmi dmon -e 100,101,155,156,112,150 -d 250 | {stamp}", self.out / f"dcgm_{node}.log")
        for node in self.turbo:
            self._bg(node, f"{TURBOSTAT[node]} --quiet --interval 1 --show Time_Of_Day_Seconds,CPU,Busy%,Bzy_MHz,CPU%c6 "
                           f"--cpu {TURBO_CPUS[node]}", self.out / f"turbostat_{node}.log")

    def stop(self) -> None:
        for node in self.nodes:
            host(node, "pkill -f 'dcgmi dmon -e 100,101,155,156,112,150' || true", check=False)
        for node in self.turbo:
            host(node, "pkill -f 'turbostat --quiet --interval 1' || true", check=False)
        for p in self.procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()


def lock_clock(gpu: int, mhz: int | None) -> None:
    if mhz is None:
        host("node1", f"nvidia-smi -i {gpu} -rgc")
    else:
        host("node1", f"nvidia-smi -i {gpu} -lgc {mhz},{mhz}")
    time.sleep(1.0)


# ---------------------------------------------------------------- experiments

TGT_SLOT = 6


def target(batch: int = 16) -> Slot:
    return Slot(TGT_SLOT, "1g", "vit_base_image", batch, role="target")


def set_batch(node: Node, s: Slot, batch: int) -> None:
    post_json(s.url(node.node) + "/control/batch", {"batchSize": batch}, 120)
    s.batch = batch


def part_lock(node: Node, rec: Recorder, reps: int) -> None:
    t = target()
    node.deploy(1, [t])
    try:
        for rep in range(1, reps + 1):
            for mhz in CLOCK_LOCKS:
                lock_clock(1, mhz)
                for b in (16, 1):
                    set_batch(node, t, b)
                    rec.window("lock", f"alone@{mhz or 'default'}", "1g@6", t, [t], rep, clock_lock=mhz or "default")
    finally:
        lock_clock(1, None)


NEIGHBOR_SETS = {
    "vision": [Slot(0, "1g", "vit_base_image", 16), Slot(1, "1g", "vit_base_image", 16), Slot(2, "1g", "vit_base_image", 16),
               Slot(3, "1g", "vit_base_image", 16), Slot(4, "2g", "vit_base_image", 16)],
    "llm": [Slot(0, "1g", "gpt2_p64_o64"), Slot(1, "1g", "gpt2_p512_o512"), Slot(2, "1g", "gpt2_p64_o64"),
            Slot(3, "1g", "gpt2_p512_o512"), Slot(4, "2g", "llama_p1024_o128")],
    # calibration R5-R11 on node1-gpu1, with the target ViT in place of resnet 1g b1 at slot 6
    "mix": [Slot(0, "1g", "gpt2_p64_o64"), Slot(1, "1g", "vit_base_image", 16), Slot(2, "1g", "gpt2_p512_o512"),
            Slot(3, "1g", "vit_base_image", 16), Slot(4, "2g", "vgg16_image", 16)],
}
LAYOUTS = {
    "1gx6+1g": [Slot(i, "1g", "vit_base_image", 16) for i in range(6)],
    "2gx3+1g": [Slot(i, "2g", "vit_base_image", 16) for i in (0, 2, 4)],
    "4g+2g+1g": [Slot(0, "4g", "vit_base_image", 16), Slot(4, "2g", "vit_base_image", 16)],
}


def idle_loaded_windows(node: Node, rec: Recorder, part: str, cond: str, layout: str, t: Slot, neigh: list[Slot], reps: int) -> None:
    for rep in range(1, reps + 1):
        for b in (16, 1):
            set_batch(node, t, b)
            rec.window(part, "idle", layout, t, [t], rep, extra=f"neighbours={cond} deployed, not driven")
            rec.window(part, cond, layout, t, [t] + neigh, rep)


def part_neighbor(node: Node, rec: Recorder, reps: int, only: list[str] | None = None, after_mix=None) -> None:
    for cond in only or ["vision", "llm", "mix"]:
        neigh = [Slot(s.start, s.profile, s.workload, s.batch) for s in NEIGHBOR_SETS[cond]]
        t = target()
        node.deploy(1, neigh + [t])
        idle_loaded_windows(node, rec, "neighbor", cond, "2g+1gx5", t, neigh, reps)
        if cond == "mix" and after_mix:
            after_mix(neigh + [t])


def part_layout(node: Node, rec: Recorder, reps: int) -> None:
    for name, slots in LAYOUTS.items():
        neigh = [Slot(s.start, s.profile, s.workload, s.batch) for s in slots]
        t = target()
        node.deploy(1, neigh + [t])
        idle_loaded_windows(node, rec, "layout", "vision", name, t, neigh, reps)


# same layout and batch as layout "1gx6+1g" (every neighbour ViT b16), but the
# neighbours run other vision models: is it the model or only the power?
DIFFMODEL = {
    "1gx6+1g": [Slot(i, "1g", "vgg16_image" if i % 2 == 0 else "resnet50_image", 16) for i in range(6)],
}


def part_diffmodel(node: Node, rec: Recorder, reps: int) -> None:
    for name, slots in DIFFMODEL.items():
        neigh = [Slot(s.start, s.profile, s.workload, s.batch) for s in slots]
        t = target()
        node.deploy(1, neigh + [t])
        idle_loaded_windows(node, rec, "layout", "vision-other-models", name, t, neigh, reps)


CHECK_WORKLOADS = "resnet50_image:1g,vit_base_image:1g,vgg16_image:1g"


def part_catalogcheck(node: Node, rec: Recorder, gpus: list[int], reps: int, workloads: str = CHECK_WORKLOADS) -> None:
    """Saturated b1 at slot 0 (where profile/newest_v3 measured), pinned to the
    CPU-pool entry (both hyperthreads) or to its first logical CPU, alternating.
    workloads: "workload:profile,..." """
    for gpu in gpus:
        entry = node.cpu_pool[gpu * 8 + 0]
        for w, profile in (x.split(":") for x in workloads.split(",")):
            for rep in range(1, reps + 1):
                for pin_name, cpu in (("core", entry), ("single", entry.split(",")[0])):
                    s = Slot(0, profile, w, 1, role="target", cpu_set=cpu)
                    node.deploy(gpu, [s])
                    rec.window("catalogcheck", f"pin={pin_name}", f"{node.node}-gpu{gpu} {profile}@0", s, [s], rep,
                               extra=f"cpu={cpu} load=saturated")
            node.teardown(gpu)


RESNET_RATES = [80.0, 120.0, None]  # None = saturating (closed loop, two in flight)


def part_resnet(node: Node, rec: Recorder, reps: int, background: list[Slot] | None) -> None:
    """resnet50 1g b1 on node1-gpu0 slot 6; pinning A = pool entry (14,70), B = one logical CPU (14)."""
    entry = node.cpu_pool[0 * 8 + 6]
    single = entry.split(",")[0]
    for rep in range(1, reps + 1):
        for pin_name, cpu in (("core", entry), ("single", single)):
            r = Slot(6, "1g", "resnet50_image", 1, role="target", cpu_set=cpu)
            node.deploy(0, [r])
            for bg in ([False, True] if background else [False]):
                drive_bg = [s for s in background if s.role != "x"] if bg else []
                for rate in RESNET_RATES:
                    rates = {r.name: rate} if rate else {}
                    rec.window("resnet", f"pin={pin_name}", "gpu0 1g@6", r, [r] + drive_bg, rep,
                               rates=rates, extra=f"cpu={cpu} load={'poisson%g' % rate if rate else 'saturated'} "
                                                  f"gpu1_background={'driven' if bg else 'idle'}")
            node.teardown(0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="lock,neighbor,resnet,layout")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--resnet-reps", type=int, default=2)
    ap.add_argument("--node", default="node1", help="catalogcheck: node to check")
    ap.add_argument("--gpus", default="0,1", help="catalogcheck: GPU indices on --node")
    ap.add_argument("--workloads", default=CHECK_WORKLOADS, help="catalogcheck: workload:profile,...")
    a = ap.parse_args()
    parts = a.parts.split(",")
    for node in ("node1", "node2"):
        AGENT_PODS[node] = agent_pod(node)
    out = HERE / "cluster_results" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-contention")
    out.mkdir(parents=True)
    (out / "command.txt").write_text(" ".join(sys.argv) + "\n")
    (out / "environment.json").write_text(json.dumps({
        "agent_pods": AGENT_PODS, "images": IMAGES, "window_s": WINDOW_S, "skip_s": SKIP_S, "vision_in_flight": VISION_IN_FLIGHT,
        "clock_locks": CLOCK_LOCKS, "target_slot": TGT_SLOT, "resnet_rates": RESNET_RATES,
        "host_time": {n: host(n, "date +%s.%N", check=False).strip() for n in AGENT_PODS}, "local_time": time.time(),
        "nvidia_smi": host(a.node, "nvidia-smi --query-gpu=index,uuid,pci.bus_id,power.limit,clocks.max.sm,driver_version "
                                     "--format=csv", check=False),
    }, indent=1))
    node = Node(a.node)
    gpus = [int(g) for g in a.gpus.split(",")] if "catalogcheck" in parts else [0, 1]
    rec = Recorder(out)
    samplers = Samplers(out, nodes=(a.node,), turbostat=(a.node,)) if parts == ["catalogcheck"] else Samplers(out)
    kubectl(["label", "node", a.node, "mig.or-sim.io/repair-paused=true", "--overwrite"])

    def bail(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, bail)
    samplers.start()
    try:
        if "lock" in parts:
            part_lock(node, rec, a.reps)
        if "neighbor" in parts:
            hook = (lambda bg: part_resnet(node, rec, a.resnet_reps, [s for s in bg if s.role == "neighbor"])) \
                if "resnet" in parts else None
            part_neighbor(node, rec, a.reps, after_mix=hook)
        elif "resnet" in parts:
            part_resnet(node, rec, a.resnet_reps, None)
        if "layout" in parts:
            part_layout(node, rec, a.reps)
        if "diffmodel" in parts:
            part_diffmodel(node, rec, a.reps)
        if "catalogcheck" in parts:
            part_catalogcheck(node, rec, gpus, a.reps, a.workloads)
    finally:
        log("cleanup")
        if "lock" in parts:
            try:
                lock_clock(1, None)
            except Exception as exc:
                log(f"rgc failed: {exc}")
        for gpu in gpus:
            try:
                node.teardown(gpu)
            except Exception as exc:
                log(f"teardown gpu{gpu} failed: {exc}")
        samplers.stop()
        kubectl(["label", "node", a.node, "mig.or-sim.io/repair-paused-"], check=False)
    log(f"done -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

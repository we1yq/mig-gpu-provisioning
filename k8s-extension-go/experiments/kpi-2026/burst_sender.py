"""Send a fixed request set (N per workload) through the runtime router and time it.

usage: burst_sender.py ROUTER_URL N OUT_JSONL workload[,workload...] [inflight_per_workload]
Each workload's N requests are released at t=0 and kept at most `inflight` in flight.
"""
import json, sys, time, threading, importlib.util, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
LT = Path(__file__).resolve().parent.parent / "three-gpu-live" / "live_traffic.py"
spec = importlib.util.spec_from_file_location("lt", LT); lt = importlib.util.module_from_spec(spec); sys.modules["lt"] = lt; spec.loader.exec_module(lt)

def main(router, n, out, workloads, inflight=64):
    rows, lock = [], threading.Lock()
    t0 = time.time()
    def one(w, i):
        payload = lt.build_request_payload(w, f"{w}-{i}")
        req = urllib.request.Request(f"{router.rstrip('/')}/infer/{w}", json.dumps(payload).encode(), {"content-type": "application/json"})
        s = time.time(); ok, err = False, ""
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                body = json.loads(r.read() or b"{}"); ok = r.status == 200 and not body.get("error")
                if not ok: err = str(body.get("error"))[:200]
        except Exception as e: err = str(e)[:200]
        e = time.time()
        with lock: rows.append({"workload": w, "i": i, "start": s - t0, "end": e - t0, "ok": ok, "error": err})
    pools = [ThreadPoolExecutor(inflight) for _ in workloads]
    futs = [p.submit(one, w, i) for p, w in zip(pools, workloads) for i in range(n)]
    for f in futs: f.result()
    with open(out, "w") as fh:
        for r in rows: fh.write(json.dumps(r) + "\n")
    summ = {"wallStartUnix": t0, "makespanSec": max(r["end"] for r in rows), "requests": len(rows),
            "ok": sum(r["ok"] for r in rows),
            "perWorkload": {w: {"ok": sum(r["ok"] for r in rows if r["workload"] == w),
                                "lastEndSec": round(max(r["end"] for r in rows if r["workload"] == w), 3)} for w in workloads}}
    print(json.dumps(summ, indent=1)); return summ

if __name__ == "__main__":
    a = sys.argv
    main(a[1], int(a[2]), a[3], a[4].split(","), int(a[5]) if len(a) > 5 else 64)

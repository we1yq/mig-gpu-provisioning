"""CIFAR-10 training job used for KPI 3 (concurrent training).

Data is preloaded to the GPU and augmented there (random crop + flip) so the
job measures accelerator throughput rather than the host data pipeline.
Prints one JSON line per log interval and a final JSON summary line.
"""
import argparse, json, os, pickle, time
import numpy as np, torch, torch.nn as nn, torchvision

p = argparse.ArgumentParser()
p.add_argument("--model", required=True); p.add_argument("--batch", type=int, default=128)
p.add_argument("--steps", type=int, default=1500); p.add_argument("--warmup", type=int, default=50)
p.add_argument("--log-every", type=int, default=20); p.add_argument("--start-at", type=float, default=0.0); p.add_argument("--size", type=int, default=32); p.add_argument("--duration", type=float, default=0.0); p.add_argument("--data", default="/data/cifar-10-batches-py")
a = p.parse_args()
torch.manual_seed(0); dev = "cuda"
xs, ys = [], []
for i in range(1, 6):
    d = pickle.load(open(f"{a.data}/data_batch_{i}", "rb"), encoding="bytes"); xs.append(d[b"data"]); ys += d[b"labels"]
x = torch.tensor(np.concatenate(xs)).view(-1, 3, 32, 32).float().div(255).to(dev)
y = torch.tensor(ys).to(dev)
mean = torch.tensor([0.4914, 0.4822, 0.4465], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.247, 0.243, 0.261], device=dev).view(1, 3, 1, 1)
x = (x - mean) / std
builders = {"resnet18": lambda: torchvision.models.resnet18(num_classes=10),
            "mobilenet_v2": lambda: torchvision.models.mobilenet_v2(num_classes=10),
            "shufflenet_v2": lambda: torchvision.models.shufflenet_v2_x1_0(num_classes=10),
            "densenet121": lambda: torchvision.models.densenet121(num_classes=10),
            "vgg11": lambda: torchvision.models.vgg11_bn(num_classes=10)}
net = builders[a.model]().to(dev).to(memory_format=torch.channels_last)
LR = {"vgg11": 0.01}   # VGG without residual paths diverges at 0.05
opt = torch.optim.SGD(net.parameters(), lr=LR.get(a.model, 0.05), momentum=0.9, weight_decay=5e-4, nesterov=True)
lossf = nn.CrossEntropyLoss(); n = x.shape[0]
def batch():
    idx = torch.randint(0, n, (a.batch,), device=dev); b = x[idx]
    b = torch.nn.functional.pad(b, (4, 4, 4, 4), mode="reflect"); i, j = np.random.randint(0, 9, 2)
    b = b[:, :, i:i + 32, j:j + 32]
    if np.random.rand() < 0.5: b = b.flip(3)
    if a.size != 32: b = torch.nn.functional.interpolate(b, size=(a.size, a.size), mode="bilinear", align_corners=False)
    return b.contiguous(memory_format=torch.channels_last), y[idx]
info = {"model": a.model, "framework": f"pytorch-{torch.__version__}", "batch": a.batch, "steps": a.steps,
        "device": torch.cuda.get_device_name(0), "visible": os.environ.get("NVIDIA_VISIBLE_DEVICES", ""),
        "memTotalGiB": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)}
print(json.dumps({"event": "start", **info}), flush=True)
net.train(); losses = []; t_start = None; step = 0
while True:
    step += 1
    if a.duration <= 0 and step > a.steps + a.warmup: break
    if a.duration > 0 and t_start is not None and time.time() - t_start >= a.duration: break
    if step == a.warmup + 1:
        torch.cuda.synchronize(); wait = a.start_at - time.time()
        print(json.dumps({"event": "barrier", "waitSec": round(wait, 2)}), flush=True)
        if wait > 0: time.sleep(wait)
        t_start = time.time()
    xb, yb = batch(); out = net(xb); loss = lossf(out, yb)
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if step > a.warmup and (step - a.warmup) % a.log_every == 0:
        l = loss.item(); losses.append(l); el = time.time() - t_start
        print(json.dumps({"event": "progress", "step": step - a.warmup, "loss": round(l, 4),
                          "samplesPerSec": round((step - a.warmup) * a.batch / el, 1), "elapsedSec": round(el, 2), "unix": time.time()}), flush=True)
torch.cuda.synchronize(); el = time.time() - t_start; done_steps = step - 1 - a.warmup
info["steps"] = done_steps; info["size"] = a.size
print(json.dumps({"event": "done", **info, "trainSec": round(el, 3), "samples": done_steps * a.batch,
                  "samplesPerSec": round(done_steps * a.batch / el, 1), "lossFirst": (losses or [None])[0], "lossLast": (losses or [None])[-1],
                  "startUnix": t_start, "maxMemGiB": round(torch.cuda.max_memory_allocated() / 2**30, 2), "endUnix": time.time()}), flush=True)

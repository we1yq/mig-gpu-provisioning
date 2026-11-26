"""CIFAR-10 Keras training job for KPI 3 (TensorFlow framework). Same output format as train_torch.py."""
import argparse, json, os, pickle, time
import numpy as np, tensorflow as tf
p = argparse.ArgumentParser()
p.add_argument("--model", default="keras_resnet"); p.add_argument("--batch", type=int, default=128)
p.add_argument("--steps", type=int, default=1500); p.add_argument("--warmup", type=int, default=50)
p.add_argument("--log-every", type=int, default=20); p.add_argument("--start-at", type=float, default=0.0); p.add_argument("--size", type=int, default=32); p.add_argument("--duration", type=float, default=0.0); p.add_argument("--data", default="/data/cifar-10-batches-py")
a = p.parse_args()
for g in tf.config.list_physical_devices("GPU"): tf.config.experimental.set_memory_growth(g, True)
xs, ys = [], []
for i in range(1, 6):
    d = pickle.load(open(f"{a.data}/data_batch_{i}", "rb"), encoding="bytes"); xs.append(d[b"data"]); ys += d[b"labels"]
x = np.concatenate(xs).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).astype("float32") / 255.0
y = np.array(ys, dtype="int32")
with tf.device("/GPU:0"):
    X = tf.constant((x - [0.4914, 0.4822, 0.4465]) / [0.247, 0.243, 0.261], dtype=tf.float32); Y = tf.constant(y)
def block(h, f, s):
    r = h
    h = tf.keras.layers.Conv2D(f, 3, s, padding="same", use_bias=False)(h); h = tf.keras.layers.BatchNormalization()(h); h = tf.keras.layers.ReLU()(h)
    h = tf.keras.layers.Conv2D(f, 3, 1, padding="same", use_bias=False)(h); h = tf.keras.layers.BatchNormalization()(h)
    if s != 1 or r.shape[-1] != f:
        r = tf.keras.layers.Conv2D(f, 1, s, use_bias=False)(r); r = tf.keras.layers.BatchNormalization()(r)
    return tf.keras.layers.ReLU()(h + r)
inp = tf.keras.Input((a.size, a.size, 3)); h = tf.keras.layers.Conv2D(64, 3, padding="same", use_bias=False)(inp)
h = tf.keras.layers.ReLU()(tf.keras.layers.BatchNormalization()(h))
for f, s in ((64, 1), (64, 1), (128, 2), (128, 1), (256, 2), (256, 1), (512, 2), (512, 1)): h = block(h, f, s)
out = tf.keras.layers.Dense(10)(tf.keras.layers.GlobalAveragePooling2D()(h))
net = tf.keras.Model(inp, out)   # ResNet-18-style network in Keras
if a.model == "keras_resnet50":   # standard Keras application (ImageNet-style stem), randomly initialised
    net = tf.keras.applications.ResNet50(weights=None, input_shape=(a.size, a.size, 3), classes=10, classifier_activation=None)
opt = tf.keras.optimizers.SGD(0.02 if a.model == "keras_resnet50" else 0.05, momentum=0.9, nesterov=True)
lossf = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
n = X.shape[0]
@tf.function(jit_compile=False)
def step_fn():
    idx = tf.random.uniform((a.batch,), 0, n, dtype=tf.int32)
    b = tf.gather(X, idx); b = tf.pad(b, [[0, 0], [4, 4], [4, 4], [0, 0]], mode="REFLECT")
    b = tf.image.random_crop(b, (a.batch, 32, 32, 3)); b = tf.image.random_flip_left_right(b)
    if a.size != 32: b = tf.image.resize(b, (a.size, a.size), method="bilinear")
    with tf.GradientTape() as t:
        l = lossf(tf.gather(Y, idx), net(b, training=True))
    opt.apply_gradients(zip(t.gradient(l, net.trainable_variables), net.trainable_variables)); return l
_g = tf.config.list_physical_devices("GPU")
gpu = tf.config.experimental.get_device_details(_g[0]).get("device_name", "") if _g else "cpu"
info = {"model": a.model, "framework": f"tensorflow-{tf.__version__}", "batch": a.batch, "steps": a.steps, "device": gpu,
        "visible": os.environ.get("NVIDIA_VISIBLE_DEVICES", "")}
print(json.dumps({"event": "start", **info}), flush=True)
losses = []
s = 0; t0 = None
while True:
    s += 1
    if a.duration <= 0 and s > a.steps + a.warmup: break
    if a.duration > 0 and t0 is not None and time.time() - t0 >= a.duration: break
    if s == a.warmup + 1:
        float(l); wait = a.start_at - time.time()
        print(json.dumps({"event": "barrier", "waitSec": round(wait, 2)}), flush=True)
        if wait > 0: time.sleep(wait)
        t0 = time.time()
    l = step_fn()
    if s > a.warmup and (s - a.warmup) % a.log_every == 0:
        lv = float(l); losses.append(lv); el = time.time() - t0
        print(json.dumps({"event": "progress", "step": s - a.warmup, "loss": round(lv, 4),
                          "samplesPerSec": round((s - a.warmup) * a.batch / el, 1), "elapsedSec": round(el, 2), "unix": time.time()}), flush=True)
float(l); el = time.time() - t0; done_steps = s - 1 - a.warmup
info["steps"] = done_steps; info["size"] = a.size
print(json.dumps({"event": "done", **info, "trainSec": round(el, 3), "samples": done_steps * a.batch,
                  "samplesPerSec": round(done_steps * a.batch / el, 1), "lossFirst": (losses or [None])[0], "lossLast": (losses or [None])[-1],
                  "startUnix": t0, "endUnix": time.time()}), flush=True)

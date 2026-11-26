# 2026 KPI self-check scripts (KPI 3, KPI 9)

Test scripts for the two year-2 performance indicators, run on one NVIDIA
A100-PCIE-40GB node of the live cluster.

| Tool | Indicator | Target |
|---|---|---|
| `03_Concurrent_Train_Check.sh` | Number of models that can be trained concurrently on one GPU (concurrent processing keeps >= 110 % of one-at-a-time throughput) | 3 |
| `09_Placement_Throughput.sh` | Inference throughput improvement of model-optimal accelerator placement over Kubernetes default placement | > 10 % |

## Setup

The scripts use `kubectl` against a cluster running the control plane in this
repository (planner, transition executor, MIG Node Agent, runtime router) and
the NVIDIA GPU Operator. Site settings are read from environment variables:

| Variable | Meaning |
|---|---|
| `KPI_GPU_NODE` | Kubernetes node name of the A100 node |
| `KPI_GPU_NODE_IP` | Address the router uses to reach runtime pods on that node |
| `OR_SIM_NODE_AGENT_URL` | MIG Node Agent endpoint, e.g. `http://<gpu-node-ip>:10684` |
| `OR_SIM_ROUTER_URL` | Runtime router endpoint, e.g. `http://<router-ip>:10680` |
| `KPI_REGISTRY` | Registry holding the runtime and training images |
| `KPI_NAMESPACE` | Experiment namespace (default `or-sim-exp`) |

Training images (KPI 3) are built from `train/`; put the CIFAR-10 python
batches under `train/data/cifar-10-batches-py` first:

```bash
docker build -f train/Dockerfile.torch --build-arg BASE_IMAGE=$KPI_REGISTRY/migrant-model-runtime:torchvision-fast3-20260930 -t $KPI_REGISTRY/kpi-train-torch:20261124d train
docker build -f train/Dockerfile.tf -t $KPI_REGISTRY/kpi-train-tf:20261124d train
```

## KPI 3: concurrent training

Five models over two frameworks (PyTorch: ResNet-18, VGG-11, MobileNetV2,
ShuffleNetV2; TensorFlow: Keras ResNet-50). Each model first trains alone on
the whole GPU (7g.40gb); then k = 3, 4, 5 jobs train at the same time, one MIG
instance per job. Throughput is measured in a 60 s window after a common start
barrier, and the normalized throughput is
`sum_i r_i(concurrent) / r_i(one at a time)`.

```bash
./03_Concurrent_Train_Check.sh precheck
./03_Concurrent_Train_Check.sh run 3 results/kpi3      # 3 repetitions
./03_Concurrent_Train_Check.sh solo results/kpi3
./03_Concurrent_Train_Check.sh summary results/kpi3
```

## KPI 9: placement throughput

The same fixed request set (5 models x 200 requests: ResNet-50, VGG-16,
ViT-Base, GPT-2, Llama) is served three ways, with the same runtime images:

- `A`: Kubernetes default, GPU preset to one 7g.40gb instance, models run one at a time
- `B`: Kubernetes default, GPU preset to the `all-balanced` MIG layout, smallest fitting profile per model
- `ours`: model-optimal placement produced by the planner and applied by the control plane

Time includes pod start-up; throughput = requests / time.

```bash
./09_Placement_Throughput.sh precheck
./09_Placement_Throughput.sh run 200 3 results/kpi9
./09_Placement_Throughput.sh summary results/kpi9
```

`node_smi.sh` runs `nvidia-smi` on the GPU node through the MIG Node Agent pod.

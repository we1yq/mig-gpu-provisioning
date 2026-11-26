"""Site settings for the KPI scripts (set through environment variables)."""
import os
NS = os.environ.get("KPI_NAMESPACE", "or-sim-exp")
AGENT = os.environ.get("OR_SIM_NODE_AGENT_URL", "")    # MIG Node Agent HTTP endpoint, e.g. http://<gpu-node-ip>:10684
ROUTER = os.environ.get("OR_SIM_ROUTER_URL", "")       # runtime router endpoint, e.g. http://<router-ip>:10680
GPU_NODE = os.environ.get("KPI_GPU_NODE", "")          # Kubernetes node name of the A100 node
NODE_IP = os.environ.get("KPI_GPU_NODE_IP", "")        # address the router uses to reach runtime pods on that node
REGISTRY = os.environ.get("KPI_REGISTRY", "localhost:5000")   # registry holding the runtime / training images

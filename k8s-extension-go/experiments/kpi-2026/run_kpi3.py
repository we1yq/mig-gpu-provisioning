"""Run KPI 3: solo (one job owns the whole GPU, 7g) and concurrent k = 3, 4, 5, REPS times each."""
import json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import kpi3
MODELS = ["keras_resnet50", "resnet18", "vgg11", "mobilenet_v2", "shufflenet_v2"]
CONC = {  # k -> (MIG layout start:size:profile, models in slot order)
    3: ("0:2:2g,2:2:2g,4:4:3g", ["resnet18", "vgg11", "keras_resnet50"]),
    4: ("0:2:2g,2:2:2g,4:2:2g,6:1:1g", ["vgg11", "keras_resnet50", "resnet18", "mobilenet_v2"]),
    5: ("0:2:2g,2:2:2g,4:1:1g,5:1:1g,6:1:1g", ["vgg11", "keras_resnet50", "resnet18", "mobilenet_v2", "shufflenet_v2"]),
}
def main(reps, root, ks):
    root = Path(root)
    for r in range(1, reps + 1):
        for m in MODELS:
            kpi3.run(f"r{r}-solo-{m}", "0:8:7g", [m], root / f"rep{r}" / "solo" / m)
        for k in ks:
            spec, models = CONC[k]
            kpi3.run(f"r{r}-k{k}", spec, models, root / f"rep{r}" / f"k{k}")
    kpi3.agent("/clear?gpuIndex=0")
if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [3, 4, 5])

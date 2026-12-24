"""Shared output locations and exclusive MILP scheduling for trace refresh."""
from contextlib import contextmanager
from pathlib import Path
import fcntl
import rerun_paths as rp

ROOT = Path(__file__).resolve().parent
TRACE = rp.results("trace", "results/section4_3_peak_trace_20260925")
OUT = rp.results("trace_refresh", "results/trace_refresh_20260925")
REPORTS = rp.reports("trace_refresh", "reports/trace_refresh_20260925")
FIGURES = rp.figures("trace_refresh", "figures/trace_refresh_20260925")


@contextmanager
def solver_lock():
    """Serialize Gurobi work across agents without repeated model-side polling."""
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "solver.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)

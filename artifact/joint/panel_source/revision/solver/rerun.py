"""Record fresh 20-second solves using the archived holdout model and selection rule."""

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parents[1] / "holdout"
NAMES = ("dwt_1005.mtx.gz", "email-Eu-core.txt.gz")
THREAD_LIMITS = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                 "MKL_NUM_THREADS": "1", "BLIS_NUM_THREADS": "1"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def run_one(name, output, cpu):
    import psutil
    import numpy as np
    import scipy
    import networkx as nx
    from scipy.optimize._highspy import _core

    process = psutil.Process()
    available = process.cpu_affinity()
    process.cpu_affinity([available[0] if cpu is None else cpu])
    spec = importlib.util.spec_from_file_location("holdout_producer", ARCHIVE / "check.py")
    producer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(producer)
    with gzip.open(ARCHIVE / "results.json.gz", "rt", encoding="utf-8") as f:
        archived = json.load(f)["graphs"][name]
    source_path = ARCHIVE / "inputs" / name
    assert digest(source_path) == archived["source_sha256"]
    ids, edges = producer.graph(source_path)
    assert ids == archived["ids"]
    n = len(ids)
    closed = [neighbours | {i} for i, neighbours in enumerate(producer.adjacency(n, edges))]
    hazard = [{v for v in ns if not ns <= closed[v]} for ns in closed]
    conflicts = [(a, b) for a, b in edges if b in hazard[a] and a in hazard[b]]
    assert len(conflicts) == archived["conflict_edges"]
    raw = {}
    original_milp = producer.milp

    def record_milp(*args, options, **kwargs):
        # The producer specifies the time limit and relative gap. The replicate
        # adds solver logging and sets the HiGHS thread count explicitly.
        effective_options = dict(options, disp=True, threads=1)
        raw["options"] = effective_options
        raw["started_utc"] = utc()
        start = time.perf_counter()
        result = original_milp(*args, options=effective_options, **kwargs)
        raw["elapsed_seconds"] = time.perf_counter() - start
        raw["finished_utc"] = utc()
        for key in ("fun", "mip_dual_bound", "mip_gap", "mip_node_count", "status", "message"):
            value = getattr(result, key, None)
            raw[key] = value.item() if hasattr(value, "item") else value
        if result.x is not None:
            incumbent = {i for i, x in enumerate(result.x) if x > 0.5}
            assert all(a in incumbent or b in incumbent for a, b in conflicts)
            assert math.isclose(result.fun, len(incumbent), abs_tol=1e-5, rel_tol=0)
            raw["incumbent_cover_indices"] = sorted(incumbent)
            raw["max_distance_from_integer"] = float(np.max(np.abs(result.x - np.rint(result.x))))
        return result

    producer.milp = record_milp
    selected, matching, bound, _ = producer.optimize(n, conflicts)
    conflict_set = set(conflicts)
    assert len({u for pair in matching for u in pair}) == 2 * len(matching)
    assert all(tuple(sorted(pair)) in conflict_set for pair in matching)
    assert all(a in selected or b in selected for a, b in conflicts)
    assert bound == max(len(matching), math.ceil(raw["mip_dual_bound"] - 1e-5))
    schedule = sorted(selected) + sorted(set(range(n)) - selected, key=lambda v: (len(closed[v]), v))
    replay = producer.replay(schedule, closed, hazard)
    assert replay["persistent_for_order"] <= len(selected)
    options = _core.HighsOptions()
    default_names = ("mip_abs_gap", "mip_feasibility_tolerance", "primal_feasibility_tolerance",
                     "dual_feasibility_tolerance", "random_seed")
    cpu_name = platform.processor()
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as cpu_key:
            cpu_name = winreg.QueryValueEx(cpu_key, "ProcessorNameString")[0].strip()
    result = {
        "study": "revision replication", "source": name, "source_sha256": digest(source_path),
        "producer_sha256": digest(ARCHIVE / "check.py"), "rerun_sha256": digest(Path(__file__)),
        "archived_results_sha256": digest(ARCHIVE / "results.json.gz"),
        "archived_reported_interval": [archived["dual_bound"], len(archived["retained"])],
        "active_vertices": n, "conflict_edges": len(conflicts),
        "environment": {
            "python": sys.version, "scipy": scipy.__version__, "numpy": np.__version__,
            "networkx": nx.__version__, "psutil": psutil.__version__,
            "highs": ".".join(str(getattr(_core, "HIGHS_VERSION_" + v)) for v in ("MAJOR", "MINOR", "PATCH")),
            "system": platform.platform(), "cpu": cpu_name, "logical_cpu_count": psutil.cpu_count(),
            "process_affinity": process.cpu_affinity(), "threads_environment": THREAD_LIMITS,
            "highs_defaults_for_unset_options": {k: getattr(options, k) for k in default_names},
        },
        "solver": raw, "matching_lower_bound": len(matching), "rounding_subtraction": 1e-5,
        "reported_integer_lower_bound": bound, "selected_upper_bound": len(selected),
        "selected_cover_indices": sorted(selected), "matching_indices": matching,
        "one_hot_order_replay": {"basis_rows_checked": replay["basis_rows_checked"],
                                 "distinct_rows": replay["persistent_for_order"],
                                 "peak_rows": replay["recycled_peak"]},
    }
    with (output / (name + ".json")).open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"Checked {name}: {len(matching)} disjoint edges, raw dual {raw['mip_dual_bound']}, "
          f"integer lower {bound}, feasible upper {len(selected)}; replayed {n} rows.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "replay")
    parser.add_argument("--cpu", type=int, help="logical CPU for each solve, default first available")
    parser.add_argument("--worker", choices=NAMES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.worker:
        run_one(args.worker, output, args.cpu)
        return
    output.mkdir(parents=True, exist_ok=False)
    for name in NAMES:
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", name,
                   "--output", str(output)]
        if args.cpu is not None:
            command += ["--cpu", str(args.cpu)]
        with (output / (name + ".log")).open("xb") as log:
            subprocess.run(command, env=dict(os.environ, **THREAD_LIMITS), stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    paths = sorted(output.iterdir())
    with (output / "SHA256SUMS").open("x", encoding="ascii") as manifest:
        for path in paths:
            manifest.write(f"{digest(path)}  {path.name}\n")


if __name__ == "__main__":
    main()

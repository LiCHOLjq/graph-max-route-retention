"""Linux/OpenMP replay of frozen max-aggregation routing arrays.

Run python time_backward.py in the artifact directory. A C++17 compiler with
OpenMP and NumPy are required. The benchmark times only the atomic scatter
including the OpenMP parallel region. Serial zero-fill, loads, reference
calculation, route construction, and post-call verification are excluded.
"""
import argparse
import csv
import ctypes
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import tempfile
import zlib


METHODS = ("id", "degree", "opt")


def bind_workers():
    allowed = sorted(os.sched_getaffinity(0))
    cores = {}
    for cpu in allowed:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            key = tuple(int((topology / name).read_text()) for name in
                        ("physical_package_id", "core_id"))
        except OSError:
            key = (0, cpu)
        cores.setdefault(key, cpu)
    if len(cores) < 8:
        raise RuntimeError(f"Eight physical cores required. Available: {len(cores)}")
    workers = [cores[key] for key in sorted(cores)[:8]]
    os.sched_setaffinity(0, workers)
    os.environ.update(OMP_PROC_BIND="close", OMP_DYNAMIC="FALSE",
                      OMP_PLACES=",".join("{" + str(c) + "}" for c in workers),
                      OMP_THREAD_LIMIT="8", OMP_NUM_THREADS="8",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return allowed, workers


def build_library(directory, compiler):
    output = Path(directory) / "backward.so"
    command = [compiler, "-O3", "-std=c++17", "-fopenmp", "-fPIC", "-shared",
               str(Path(__file__).with_name("backward.cpp")), "-o", str(output)]
    subprocess.run(command, check=True)
    library = ctypes.CDLL(str(output))
    library.backward.argtypes = [ctypes.c_void_p] * 3 + [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int]
    library.backward.restype = ctypes.c_double
    library.observed_cpus.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    library.observed_cpus.restype = ctypes.c_int
    return library, command[1:6]


def measure(np, library, path, repeats):
    case = path.stem.removeprefix("routes_")
    seed = zlib.crc32(case.encode()) ^ 20261124
    with np.load(path, allow_pickle=False) as traces:
        n = int(traces["n"].item())
        routes = {method: np.ascontiguousarray(traces[method]) for method in METHODS}
    rows, channels = routes["id"].shape
    if rows < 1 or channels < 1 or n < 1 or n > 2**31 - 1:
        raise ValueError(f"{case}: invalid dimensions")
    rng = np.random.default_rng(seed)
    # Small signed dyadics make every partial float32 sum exact under the
    # checked bound below, irrespective of the order of atomic additions.
    numerators = rng.choice(np.array([-3, -1, 1, 3], dtype=np.int8),
                            size=(rows, channels))
    upstream = np.asarray(numerators, dtype=np.float32) / np.float32(8)
    gradient = np.empty((n, channels), dtype=np.float32)
    references = {}
    for name, winners in routes.items():
        if (winners.shape != (rows, channels) or winners.dtype != np.int32 or
                winners.min() < 0 or winners.max() >= n):
            raise ValueError(f"{case}: invalid {name} route")
        ref = np.empty_like(gradient)
        for channel in range(channels):
            ids = winners[:, channel]
            if 3 * int(np.bincount(ids).max()) > 2**24:
                raise ValueError("Exact float32 accumulation bound exceeded")
            # Independent serial weighted histogram, computed in float64.
            ref[:, channel] = np.bincount(ids, weights=numerators[:, channel],
                                           minlength=n) / 8
        references[name] = ref
    timings = []
    order_rng = random.Random(seed + 1)
    for block in range(-2, repeats):
        cells = [(method, threads) for method in METHODS for threads in (1, 8)]
        order_rng.shuffle(cells)
        for position, (method, threads) in enumerate(cells):
            elapsed = library.backward(routes[method].ctypes.data, upstream.ctypes.data,
                                       gradient.ctypes.data, n, rows, channels, threads)
            if not np.array_equal(gradient, references[method]):
                raise RuntimeError(f"{case}: incorrect gradients in {method}/{threads}")
            if block >= 0:
                timings.append(dict(case=case, method=method, threads=threads,
                                    block=block, position=position, n_sources=n,
                                    n_rows=rows, channels=channels, seed=seed,
                                    seconds=elapsed, verified=1))
    return timings


def write_csv(path, rows):
    staging = path.with_suffix(path.suffix + ".tmp")
    with staging.open("w", newline="") as output:
        writer = csv.DictWriter(output, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    staging.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    paths = sorted(args.results.glob("routes_*.npz"))
    if not paths or args.repeats < 9:
        parser.error("Provide routes_*.npz and at least nine measured blocks")
    allowed, workers = bind_workers()
    import numpy as np
    compiler = os.environ.get("CXX", "g++")
    timings = []
    with tempfile.TemporaryDirectory() as directory:
        library, flags = build_library(directory, compiler)
        observed = {}
        for threads in (1, 8):
            cpus = (ctypes.c_int * threads)()
            actual = library.observed_cpus(threads, cpus)
            if actual != threads or len(set(cpus)) != threads or not set(cpus) <= set(workers):
                raise RuntimeError(f"Unexpected worker placement: {list(cpus)}")
            observed[threads] = list(cpus)
        for path in paths:
            timings.extend(measure(np, library, path, args.repeats))
            print(f"Verified {path.name}", flush=True)
    samples = {}
    for row in timings:
        key = (row["case"], row["method"], row["threads"])
        samples.setdefault(key, []).append(row["seconds"])
    summary = [dict(case=case, method=method, threads=threads, repeats=len(values),
                    median_seconds=statistics.median(values))
               for (case, method, threads), values in sorted(samples.items())]
    write_csv(args.results / "backward_raw.csv", timings)
    write_csv(args.results / "backward_summary.csv", summary)
    meta = dict(platform=platform.platform(), numpy=np.__version__,
                compiler=subprocess.check_output([compiler, "--version"], text=True).splitlines()[0],
                flags=flags, allowed_cpu_ids=allowed, selected_cpu_ids=workers,
                observed_cpu_ids=observed, warmup_blocks=2, measured_blocks=args.repeats,
                timing="Atomic scatter and OpenMP launch/join; serial zero-fill, route generation, "
                       "loads, scalar reference, and verification excluded.",
                placement=os.environ["OMP_PLACES"])
    (args.results / "backward_environment.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

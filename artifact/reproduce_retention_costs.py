"""Linux fixed-cap order costs and paired scatter replay on Cora and CiteSeer.

From the artifact directory, run
  taskset -c 16-23 python reproduce_retention_costs.py --out results/new_costs
using eight available physical cores (substitute the local CPU numbers).
The destination must be new. Input tensors, caps and method recipes are frozen.
Independent verification checks each feasible order's forward maxima, peak
and edits. The CiteSeer lower bound is taken from the numerical MILP solver.
"""
import argparse
import csv
import ctypes
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch

import time_backward


HERE = Path(__file__).resolve().parent
METHODS = ("degree", "lex", "relocate", "best")
CASES = {"citeseer": (29, (4144, 151, 115, 109)), "cora": (86, (9027, 473, 390, 359))}
SETUP_REPEATS = 7


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


def time_call(action):
    start = perf_counter()
    value = action()
    return value, perf_counter() - start


def build_repair(directory, compiler):
    # Compile the historical search with the sole stopping condition changed
    # from elapsed seconds to the exact archived number of attempted proposals.
    template = (HERE / "cora_repair.cpp").read_text()
    old = ("if (attempts%512==0 && std::chrono::duration<double>"
           "(std::chrono::steady_clock::now()-start).count()>=budget) break;")
    if template.count(old) != 1:
        raise RuntimeError("Unexpected repair source; check the stopping condition")
    source = directory / "fixed_repair.cpp"
    source.write_text(template.replace(old, "if (attempts >= budget) break;"))
    binary = directory / "repair"
    subprocess.run([compiler, "-O3", "-std=c++17", str(source), "-o", str(binary)], check=True)
    return binary


def repair(binary, directory, n, edges, cap, prior, record):
    import numpy as np

    instance, result = directory / "instance", directory / "priority"
    with instance.open("w") as target:
        print(n, len(edges), cap, sum(map(len, edges)), record["seed"], file=target)
        for c, column in enumerate(edges):
            for group in column:
                print(c, len(group), *sorted(group), file=target)
        print(*prior, file=target)
    reply = subprocess.check_output(
        [binary, instance, result, str(record["attempts"])], text=True)
    best, attempts, accepted, improvements = map(int, reply.split())
    if [best, attempts, accepted, improvements] != [
            record[k] for k in ("edits", "attempts", "accepted", "improvements")]:
        raise ValueError("Seeded Cora proposal stream did not reproduce the archived trajectory")
    return np.loadtxt(result, dtype=np.int32)


def generation_phase(work, graph):
    # A fresh subprocess is pinned before loading NumPy, SciPy or HiGHS.
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    import numpy as np
    import scipy
    from audit_release import from_features, measured_peak, winners_digest
    from data import load_graph, load_labels
    from exact_edits import exact_edits
    from experiment import features, tie_sets
    from retention import _Snapshot, retain

    cap, edits = CASES[graph]
    results = HERE / "results"
    adj, raw = load_graph(graph)
    labels = load_labels(graph)
    n = len(adj)
    x = features(raw, labels)[0]["bit1"]
    canonical = from_features(adj, x, np.arange(n))
    expected = dict(zip(METHODS, edits))
    with np.load(results / f"retention_order_{graph}_bit1_{cap}.npz", allow_pickle=False) as f:
        archived = {m: f[m] for m in METHODS[:-1]}
    bestfile = (results / "cora_extended/repair_order_bit1_86.npz" if graph == "cora"
                else results / "best_citeseer_bit1_29.npz")
    with np.load(bestfile, allow_pickle=False) as f:
        archived["best"] = f["order"]

    extraction = []
    for b in range(-1, SETUP_REPEATS):
        (edges, _, maxima), elapsed = time_call(lambda: tie_sets(adj, x))
        if b >= 0:
            extraction.append(elapsed)

    def validate(order, target):
        winners = from_features(adj, x, order)
        if (measured_peak(winners, n) != cap or np.count_nonzero(winners != canonical) != target
                or not np.array_equal(x[winners, np.arange(x.shape[1])], maxima)):
            raise ValueError("Incorrect forward values, peak, or edit count")
        return np.ascontiguousarray(winners, dtype=np.int32)

    actions = {
        "degree": lambda: np.argsort([len(row) for row in adj], kind="stable"),
        "lex": lambda: _Snapshot(n, edges, cap).build("lex"),
        "relocate": lambda: retain(n, edges, cap)["relocate"],
    }
    repair_record = None
    if graph == "citeseer":
        def exact():
            answer = exact_edits(n, edges, cap, seconds=15)
            if answer["status"] != "optimal" or answer["lower"] != expected["best"]:
                raise ValueError("Failed to certify the CiteSeer solution")
            return answer["order"]
        actions["best"] = exact
    else:
        binary = build_repair(work, os.environ.get("CXX", "g++"))
        repair_record = json.loads((results / "cora_extended/repair_bit1_86.json").read_text())

    generation = {m: [] for m in METHODS}
    equal_archived_order = {}
    equal_archived_winners = {}
    routes = {m: validate(archived[m], expected[m]) for m in METHODS}
    shuffle = random.Random(20261126)

    def check(name, order):
        generated = validate(order, expected[name])
        same_order = np.array_equal(order, archived[name])
        if not np.array_equal(generated, routes[name]):
            raise ValueError(
                f"{graph}/{name}: regenerated winners differ from the archived scatter input")
        equal_archived_order[name] = same_order and equal_archived_order.get(name, True)
        equal_archived_winners[name] = True

    for b in range(-1, SETUP_REPEATS):
        shuffled = list(actions)
        shuffle.shuffle(shuffled)
        for name in shuffled:
            order, elapsed = time_call(actions[name])
            check(name, order)
            if b >= 0:
                generation[name].append(elapsed)
    if graph == "cora":
        def complete_recipe():
            initial = retain(n, edges, cap)["relocate"]
            return repair(binary, work, n, edges, cap, initial, repair_record)
        order, elapsed = time_call(complete_recipe)
        check("best", order)
        if not equal_archived_order["best"]:
            raise ValueError("Fixed-budget repair did not reproduce the original Cora witness")
        generation["best"].append(elapsed)

    verification = {m: [] for m in METHODS}
    for b in range(-1, SETUP_REPEATS):
        shuffled = list(METHODS)
        shuffle.shuffle(shuffled)
        for name in shuffled:
            _, elapsed = time_call(lambda: validate(archived[name], expected[name]))
            if b >= 0:
                verification[name].append(elapsed)
    # time_backward.measure uses the key 'id' as its shape reference. Here it
    # holds degree, and is relabeled immediately on output. This preserves the
    # original compiler, gradient, warmups, shuffle, histogram and timing loop.
    np.savez(work / f"routes_{graph}_bit1.npz", id=routes["degree"], n=n,
             **{m: routes[m] for m in METHODS[1:]})
    report = dict(graph=graph, cap=cap, nodes=n, rows=canonical.shape[0],
                  channels=x.shape[1], cells=canonical.size, cpu=cpu,
                  numpy=np.__version__, scipy=scipy.__version__,
                  tie_extraction_seconds=extraction, generation_seconds=generation,
                  validation_seconds=verification, verified_edits=expected,
                  all_generated_equal_archived_order=equal_archived_order,
                  all_generated_equal_archived_winners=equal_archived_winners,
                  archived_route_sha256={m: winners_digest(r) for m, r in routes.items()},
                  repair_proposals=repair_record["attempts"] if repair_record else None)
    write_json(work / f"{graph}.json", report)
    print(f"{graph}: validated four archived orders and generated costs", flush=True)


def scatter_phase(work, blocks):
    _, cores = time_backward.bind_workers()
    import numpy as np

    compiler = os.environ.get("CXX", "g++")
    library, flags = time_backward.build_library(work, compiler)
    observed = {}
    for threads in (1, 8):
        ids = (ctypes.c_int * threads)()
        actual = library.observed_cpus(threads, ids)
        if actual != threads or len(set(ids)) != threads or not set(ids) <= set(cores):
            raise ValueError(f"Unexpected worker placement: {list(ids)}")
        observed[threads] = list(ids)
    rows = []
    with patch.object(time_backward, "METHODS", ("id", *METHODS[1:])):
        for graph in CASES:
            rows.extend(time_backward.measure(np, library, work / f"routes_{graph}_bit1.npz", blocks))
    for row in rows:
        if row["method"] == "id":
            row["method"] = "degree"
    time_backward.write_csv(work / "scatter_raw.csv", rows)
    env = dict(physical_cores=cores, observed_cpus=observed, compiler_flags=flags,
               compiler=subprocess.check_output([compiler, "--version"], text=True).splitlines()[0],
               python=sys.version.split()[0], numpy=np.__version__, warmup_blocks=2,
               measured_blocks=blocks, kernel_sha256=digest(HERE / "backward.cpp"))
    write_json(work / "environment.json", env)


def summarize(work):
    import numpy as np

    with (work / "scatter_raw.csv").open() as stream:
        raw = list(csv.DictReader(stream))
    if not all(r["verified"] == "1" for r in raw):
        raise ValueError("Unverified scatter gradient")
    summary = []
    for graph in CASES:
        setup = json.loads((work / f"{graph}.json").read_text())
        durations = {}
        for method in METHODS:
            points = {int(r["block"]): float(r["seconds"]) for r in raw
                      if r["case"] == graph + "_bit1" and r["method"] == method and r["threads"] == "8"}
            durations[method] = np.array([points[k] for k in range(len(points))])
        for method in METHODS:
            t = durations[method]
            diff = (t - durations["degree"]) * 1e6
            gen = setup["generation_seconds"][method]
            verify = setup["validation_seconds"][method]
            summary.append(dict(graph=graph, method=method, cap=setup["cap"],
                                edits=setup["verified_edits"][method], generation_n=len(gen),
                                generation_ms=statistics.median(gen)*1000,
                                extraction_ms=(statistics.median(setup["tie_extraction_seconds"])*1000
                                               if method != "degree" else 0.0),
                                verification_ms=statistics.median(verify)*1000,
                                scatter8_us=float(np.median(t)*1e6),
                                paired_delta_vs_degree_us=float(np.median(diff)),
                                paired_q25_us=float(np.quantile(diff, .25)),
                                paired_q75_us=float(np.quantile(diff, .75)),
                                faster_blocks=int(sum(diff < 0)), blocks=len(t)))
    write_json(work / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results" / "retention_costs")
    parser.add_argument("--blocks", type=int, default=101)
    parser.add_argument("--phase", choices=(*CASES, "scatter"), help=argparse.SUPPRESS)
    parser.add_argument("--work", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.phase == "scatter":
        scatter_phase(args.work, args.blocks)
        return
    if args.phase in CASES:
        generation_phase(args.work, args.phase)
        return
    if args.out.exists() or args.blocks < 15:
        parser.error("Choose a new output directory and at least 15 measured blocks")
    _, cores = time_backward.bind_workers()
    # Preserve the full externally selected affinity for the scatter subprocess.
    # The original binder may select by package/core order, not logical CPU ID.
    os.sched_setaffinity(0, cores)
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        for phase in (*CASES, "scatter"):
            env = os.environ.copy()
            env.update(PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       BLIS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
            if phase != "scatter":
                env.update(OMP_NUM_THREADS="1", OMP_THREAD_LIMIT="1", OMP_PROC_BIND="false")
                env.pop("OMP_PLACES", None)
            subprocess.run([sys.executable, __file__, "--phase", phase, "--work", str(work),
                            "--blocks", str(args.blocks)], check=True, env=env)
        summarize(work)
        args.out.mkdir(parents=True, exist_ok=False)
        for name in ("cora.json", "citeseer.json", "scatter_raw.csv", "environment.json", "summary.json"):
            shutil.copyfile(work / name, args.out / name)
        files = sorted(args.out.iterdir())
        (args.out / "SHA256SUMS").write_text("".join(f"{digest(f)}  {f.name}\n" for f in files))


if __name__ == "__main__":
    main()

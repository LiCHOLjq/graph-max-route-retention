"""Replay one Cora edit instance with a longer budget, preserving prior files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from exact_edits import exact_edits
from retention_study import instances


def replay(n, edges, order):
    rank = np.empty(n, dtype=int)
    assert np.array_equal(np.sort(order), np.arange(n))
    rank[order] = np.arange(n)
    changes = peak = 0
    for col in edges:
        winners = [min(g, key=rank.__getitem__) for g in col]
        changes += sum(v != min(g) for v, g in zip(winners, col))
        peak = max(peak, int(np.max(np.bincount(winners, minlength=n))))
    return peak, int(changes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("bit1", "bit2", "raw16"))
    p.add_argument("cap", type=int)
    p.add_argument("--seconds", type=float, default=160)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    stem = f"{args.mode}_{args.cap}"
    path = out / (stem + ".json")
    if path.exists():
        raise FileExistsError(path)
    _, adj, edges = next(item for item in instances("cora") if item[0] == args.mode)
    n = len(adj)
    archive = Path(__file__).resolve().parent / "results"
    clean = json.loads((archive / "clean_replay.json").read_text())["comparisons"]
    previous, = [c for c in clean if (c["graph"], c["mode"], c["cap"]) == ("cora", args.mode, args.cap)]
    prior_lb = max(previous["first"][0], previous["clean"][0])
    prior_ub = min(previous["first"][1], previous["clean"][1])
    prior_file = archive / f"best_cora_{stem}.npz"
    with np.load(prior_file, allow_pickle=False) as saved:
        prior = saved["order"].copy()
    assert replay(n, edges, prior) == (args.cap, prior_ub)
    start = perf_counter()
    result = exact_edits(n, edges, args.cap, seconds=args.seconds)
    elapsed = perf_counter() - start
    order = np.array(result.pop("order"), dtype=np.int32)
    peak, edits = replay(n, edges, order)
    assert edits == result["upper"] and peak <= args.cap
    keep = order if edits < prior_ub else prior
    best_peak, upper = replay(n, edges, keep)
    lower = max(prior_lb, result["lower"])
    assert lower <= upper
    np.savez_compressed(out / f"order_{stem}.npz", order=keep.astype(np.int32))
    report = dict(graph="cora", mode=args.mode, cap=args.cap, budget_seconds=args.seconds,
                  solver_elapsed_seconds=elapsed, prior_interval=[prior_lb, prior_ub],
                  interval=[lower, upper], achieved_peak=best_peak, numerical_solver=result,
                  baseline_order_sha256=hashlib.sha256(prior_file.read_bytes()).hexdigest(),
                  scipy=scipy.__version__, numpy=np.__version__, affinity=sorted(os.sched_getaffinity(0)))
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(stem, report["prior_interval"], report["interval"], flush=True)


if __name__ == "__main__":
    main()

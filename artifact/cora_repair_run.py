"""Improve feasible Cora upper bounds by bounded single-source moves and swaps."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import numpy as np

from cora_extended import replay
from retention_study import instances


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["bit1","bit2","raw16"])
    p.add_argument("cap", type=int)
    p.add_argument("--seconds", type=float, default=90)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    stem = f"{args.mode}_{args.cap}"
    args.out.mkdir(exist_ok=True, parents=True)
    dest = args.out / f"repair_{stem}.json"
    if dest.exists():
        raise FileExistsError(dest)
    _, adj, edges = next(it for it in instances("cora") if it[0] == args.mode)
    n = len(adj)
    with np.load(Path(__file__).parent / "results" / f"best_cora_{stem}.npz") as ar:
        prior = ar["order"]
    start_peak, initial = replay(n, edges, prior)
    assert start_peak <= args.cap
    seed = 20261124 + args.cap * 31 + len(edges)
    with tempfile.TemporaryDirectory() as d:
        input_path, order_path = Path(d)/"input", Path(d)/"order"
        with input_path.open("w") as f:
            print(n, len(edges), args.cap, sum(map(len,edges)), seed, file=f)
            for c, col in enumerate(edges):
                for g in col:
                    print(c, len(g), *sorted(g), file=f)
            print(*prior, file=f)
        start = perf_counter()
        response = subprocess.run([args.binary.resolve(),input_path,order_path,str(args.seconds)],
                                  capture_output=True, text=True, check=True)
        elapsed = perf_counter() - start
        order = np.loadtxt(order_path, dtype=np.int32)
    best, attempts, accepted, improvements = map(int,response.stdout.split())
    peak, changes = replay(n,edges,order)
    assert peak <= args.cap and changes == best <= initial
    np.savez_compressed(args.out/f"repair_order_{stem}.npz",order=order)
    row = dict(graph="cora",mode=args.mode,cap=args.cap,seed=seed,initial_edits=initial,
               achieved_peak=peak,edits=best,attempts=attempts,accepted=accepted,
               improvements=improvements,budget_seconds=args.seconds,elapsed_seconds=elapsed,
               affinity=sorted(os.sched_getaffinity(0)))
    dest.write_text(json.dumps(row,indent=2)+"\n")
    print(stem,initial,best,peak,attempts,flush=True)


if __name__ == "__main__":
    main()

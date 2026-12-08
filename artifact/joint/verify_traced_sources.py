"""Recompute traced Cora destinations and compare the two sources' feature rows.

Run this script to check the archived audit. Use --out PATH to write a fresh
report. It needs NumPy and the frozen Cora input, and imports no replay code.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "results/traced_sources_audit.json"


def trace(x, closed, execution, priority):
    rank, position = np.argsort(priority), np.argsort(execution)
    channels = np.arange(x.shape[1])
    current = x.copy()
    origin = np.full(x.shape, -1, dtype=np.int32)
    reference = np.empty_like(origin)
    for v in execution:
        row = np.array(sorted(closed[v]))
        # A later reader may consume an overwritten row on neighborhood inclusion.
        live = np.array([position[u] < position[v] and closed[u] <= closed[v] for u in row])
        original = x[row]
        maximum = original.max(axis=0)
        first = np.where(original == maximum, rank[row, None], len(x)).argmin(axis=0)
        reference[v] = row[first]
        values = original.copy()
        values[live] = current[row[live]]
        donor = np.broadcast_to(row[:, None], values.shape).copy()
        donor[live] = origin[row[live]]
        current[v] = values.max(axis=0)
        if not np.array_equal(maximum, current[v]):
            raise ValueError("In-place and synchronous forward values disagree.")
        first = np.where(values == current[v], rank[row, None], len(x)).argmin(axis=0)
        origin[v] = donor[first, channels]
    return reference, origin, current


def build_report():
    vjp = json.loads((ROOT / "results/trained_vjp.json").read_text(encoding="utf8"))
    expected = {(r["execution"], r["priority"]): r["modes"]["traced_naive"] for r in vjp["runs"]}
    if set(expected) != {(e, p) for e in ("id", "degree", "rcm") for p in ("id", "minimax")}:
        raise ValueError("The archived VJP record must contain the six specified order pairs.")
    with np.load(ROOT / "inputs/cora.npz", allow_pickle=False) as bundle:
        x, upstream = bundle["x_trained64"], bundle["upstream"]
        ids, ptr, idx = bundle["original_ids"], bundle["ptr"], bundle["idx"]
        closed = [set(idx[a:b].tolist()) for a, b in zip(ptr, ptr[1:])]
        ptr, idx, data = (bundle["training_" + k] for k in ("indptr", "indices", "data"))
        dimension = int(bundle["training_shape"][1])
        # Accumulate CSR entries by term to support unsorted rows and duplicate indices.
        def normalized_input(u):
            dense = np.zeros(dimension, dtype=data.dtype)
            a, b = ptr[u:u + 2]
            np.add.at(dense, idx[a:b], data[a:b])
            return dense

        pairs, runs = {}, []
        for (execution, priority), recorded in expected.items():
            sync, traced, values = trace(x, closed, bundle["trained64_order_" + execution],
                                         bundle["trained64_order_" + priority])
            edits = sync != traced
            counts = dict(edited_winners=int(edits.sum()),
                          edited_positive_max_winners=int((edits & (values > 0)).sum()),
                          edited_winners_nonzero_upstream=int((edits & (upstream != 0)).sum()))
            if any(recorded[k] != v for k, v in counts.items()):
                raise ValueError(f"Independent winner counts disagree at {execution}/{priority}.")
            pair_counts = Counter(zip(sync[edits].tolist(), traced[edits].tolist()))
            per_pair = {}
            for (u, v), count in sorted(pair_counts.items()):
                name = f"{u}->{v}"
                left, right = normalized_input(u), normalized_input(v)
                pairs[name] = dict(synchronous_cora_id=str(ids[u]), traced_cora_id=str(ids[v]),
                                   input_dimension=dimension,
                                   synchronous_nonzero_terms=int(np.count_nonzero(left)),
                                   traced_nonzero_terms=int(np.count_nonzero(right)),
                                   different_input_coordinates=int(np.count_nonzero(left != right)))
                per_pair[name] = count
            runs.append(dict(execution=execution, priority=priority, **counts,
                             counts_by_source_pair=per_pair))
    return dict(scope="Frozen Cora seed 107, 64 learned channels, closed neighborhoods.",
                source_pair_key="Synchronous internal source ID -> traceback internal source ID.",
                upstream="Archived derivative of mean training-label cross-entropy at the output cell.",
                cells_per_order_pair=int(x.size), source_pairs=pairs, runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = build_report()
    if args.out is None:
        if report != json.loads(ARCHIVE.read_text(encoding="utf8")):
            raise SystemExit("Recomputed source audit differs from the archived JSON.")
        print("Verified all six traced-source records against the archived audit.")
    else:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")

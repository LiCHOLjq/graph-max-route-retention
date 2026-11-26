"""Sensitivity of graph-pool routing changes to the reference ID order."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiment import peak, route
from retention import retain
from retention_study import instances
from solver import optimize


def run(graph):
    out = Path(__file__).resolve().parent / "results"
    # The feature fit and quantization always use the original order and split.
    mode, adj, edges = next(instances(graph))
    assert mode == "bit1"
    n = len(adj)
    ids = np.arange(n)
    degrees = np.array([len(nb) for nb in adj])
    cap = optimize(n, edges)[1]
    previous = json.loads((out / f"retention_{graph}.json").read_text("utf-8"))
    frozen = next(row for row in previous if row["mode"] == mode)
    assert cap == frozen["k_star"]
    original_peak = peak(route(n, edges, ids), n)
    assert original_peak == frozen["id_peak"]
    rows = []
    for seed in range(7300, 7310):
        # This permutation gives the original vertex at each reassigned ID.
        old_of_new = np.random.default_rng(seed).permutation(n)
        new_of_old = np.argsort(old_of_new)
        relabeled = [
            [tuple(sorted(int(new_of_old[v]) for v in group)) for group in column]
            for column in edges
        ]
        candidates = retain(n, relabeled, cap)
        degree_order = np.argsort(degrees[old_of_new], kind="stable")
        orders = {"id": ids, "degree": degree_order,
                  "lex": candidates["lex"], "relocate": candidates["relocate"]}
        reference = route(n, relabeled, ids)
        row = {"seed": seed, "n_cells": int(reference.size)}
        for method, order in orders.items():
            assert np.array_equal(np.sort(order), ids)
            winners = route(n, relabeled, order)
            original = route(n, edges, old_of_new[order])
            assert np.array_equal(old_of_new[winners], original)
            row[f"{method}_peak"] = peak(winners, n)
            row[f"{method}_edits"] = int((winners != reference).sum())
        row["degree_feasible"] = row["degree_peak"] <= cap
        row["id_optimal"] = row["id_peak"] == cap
        assert row["id_peak"] >= cap and row["degree_peak"] >= cap
        assert row["lex_peak"] == row["relocate_peak"] == cap
        assert row["relocate_edits"] <= row["lex_edits"]
        if row["id_optimal"]:
            assert row["lex_edits"] == row["relocate_edits"] == 0
        rows.append(row)
    result = {
        "graph": graph, "mode": mode, "k_star": cap, "n_cells": rows[0]["n_cells"],
        "original_id_peak": original_peak, "original_id_optimal": original_peak == cap,
        "random_id_optimal_count": sum(row["id_optimal"] for row in rows),
        "seeds": list(range(7300, 7310)), "trials": rows,
    }
    target = out / f"sensitivity_{graph}.json"
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(graph, cap, result["random_id_optimal_count"], len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", choices=("cora", "citeseer", "cornell", "texas"))
    run(parser.parse_args().graph)

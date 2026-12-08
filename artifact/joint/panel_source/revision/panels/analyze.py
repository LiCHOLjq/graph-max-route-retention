"""Compute post hoc boundary diagnostics and exact peak costs for the frozen panels."""

from collections import deque
import argparse
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
ALPHA = HERE.parents[1] / "alpha"
PRIMARY = runpy.run_path(str(ALPHA / "study.py"))
INDEPENDENT = runpy.run_path(str(ALPHA / "check.py"))
SOURCE_NAMES = {
    "1138_bus.mtx.gz": "1138_bus",
    "bcsstk14.mtx.gz": "BCSSTK14",
    "ca-GrQc.txt.gz": "CA-GrQc",
    "facebook_combined.txt.gz": "Facebook",
}
POLICIES = ("id", "rcm", "cover_first", "archived_order", "optimal")


def masks(rows):
    return [sum(1 << v for v in row) for row in rows]


@lru_cache
def subset_layers(n):
    states = np.arange(1 << n, dtype=np.int32)
    sizes = np.fromiter((s.bit_count() for s in range(len(states))), np.uint8)
    return states, [states[sizes == i] for i in range(n + 1)]


def exact_peak(unsafe):
    """Minimax prefix DP, returning an attaining order as local indices."""
    n = len(unsafe)
    states, layers = subset_layers(n)
    outgoing = masks(unsafe)
    frontier = np.zeros(len(states), dtype=np.uint8)
    for u, neighbors in enumerate(outgoing):
        frontier += ((states & (1 << u)) != 0) & ((~states & neighbors) != 0)
    best = np.full(len(states), n + 1, dtype=np.uint8)
    best[0] = 0
    for layer in layers[1:]:
        # All one-vertex deletions lie in the previous layer.
        previous = np.full(len(layer), n + 1, dtype=np.uint8)
        for u in range(n):
            bit = 1 << u
            has_u = (layer & bit) != 0
            previous[has_u] = np.minimum(previous[has_u], best[layer[has_u] ^ bit])
        best[layer] = np.maximum(frontier[layer], previous)
    order_backwards = []
    state = len(states) - 1
    while state:
        eligible = [u for u in range(n) if state & (1 << u)]
        u = min(eligible, key=lambda v: (best[state ^ (1 << v)], v))
        order_backwards.append(u)
        state ^= 1 << u
    return int(best[-1]), order_backwards[::-1]


def feasible_below(closed, budget):
    """Independent yes/no check using unsafe donors of the suffix, then prefix reachability."""
    n = len(closed)
    states, layers = subset_layers(n)
    donors = np.zeros(len(states), dtype=np.int32)
    popcount = np.zeros(len(states), dtype=np.uint8)
    for reader in range(n):
        bit = 1 << reader
        sources = sum(1 << u for u in closed[reader] if closed[u] - closed[reader])
        donors[bit:2 * bit] = donors[:bit] | sources
        popcount[bit:2 * bit] = popcount[:bit] + 1
    suffixes = states ^ (len(states) - 1)
    allowed = popcount[states & donors[suffixes]] <= budget
    reachable = np.zeros(len(states), dtype=bool)
    reachable[0] = bool(allowed[0])
    for layer in layers[1:]:
        candidates = layer[allowed[layer]]
        for u in range(n):
            bit = 1 << u
            with_u = candidates[(candidates & bit) != 0]
            reachable[with_u] |= reachable[with_u ^ bit]
        if not reachable[layer].any():
            return False
    return bool(reachable[-1])


def hazard(closed):
    return [{v for v in nbrs if not nbrs <= closed[v]} for nbrs in closed]


def replay(closed, unsafe, order):
    """Allocate reusable slots and check the actual one-hot result after each write."""
    n = len(order)
    assert sorted(order) == list(range(n))
    position = {u: i for i, u in enumerate(order)}
    ends = [[] for _ in order]
    keep = set()
    for u in order:
        later = [position[v] for v in unsafe[u] if position[v] > position[u]]
        if later:
            ends[max(later)].append(u)
            keep.add(u)
    data = [1 << u for u in range(n)]
    original_masks = masks(closed)
    owners, free, pool, cut_sizes = {}, [], [], [0]
    for i, v in enumerate(order):
        acc = 0
        for u in closed[v]:
            acc |= pool[owners[u]] if u in owners else data[u]
        assert acc == original_masks[v]
        for u in ends[i]:
            free.append(owners.pop(u))
        if v in keep:
            if not free:
                free.append(len(pool))
                pool.append(0)
            owners[v] = free.pop()
            pool[owners[v]] = data[v]
        data[v] = acc
        cut_sizes.append(len(owners))
    assert not owners and max(cut_sizes) == len(pool)
    return {"order": order, "peak": len(pool), "distinct": len(keep), "cut_sizes": cut_sizes}


def small_graph_control():
    """Compare DP with direct execution on every permutation of every graph, n=2..4."""
    checked = orders = 0
    for n in range(2, 5):
        edges = list(combinations(range(n), 2))
        for edge_mask in range(1 << len(edges)):
            closed = [{u} for u in range(n)]
            for k, (u, v) in enumerate(edges):
                if edge_mask & (1 << k):
                    closed[u].add(v)
                    closed[v].add(u)
            unsafe = hazard(closed)
            optimum, witness = exact_peak(unsafe)
            costs = [replay(closed, unsafe, list(p))["peak"] for p in permutations(range(n))]
            assert optimum == min(costs) == replay(closed, unsafe, witness)["peak"]
            checked += 1
            orders += len(costs)
    return {"labeled_graphs": checked, "orders_replayed": orders}


def rcm_order(closed):
    """RCM with an explicit minimum-degree start and ascending degree/ID ties."""
    pending = set(range(len(closed)))
    order = []
    def key(v):
        return len(closed[v]), v

    while pending:
        root = min(pending, key=key)
        pending.remove(root)
        queue = deque([root])
        while queue:
            u = queue.popleft()
            order.append(u)
            neighbors = sorted(closed[u] & pending, key=key)
            queue.extend(neighbors)
            pending.difference_update(neighbors)
    return order[::-1]


def analyze_panel(full_closed, panel):
    ids = panel["ids"]
    assert ids == sorted(ids) and len(ids) == len(set(ids)) == 18
    selected = set(ids)
    loc = {v: i for i, v in enumerate(ids)}
    closed = [{loc[w] for w in selected & full_closed[v]} for v in ids]
    unsafe = hazard(closed)
    local_edges, inherited_edges = set(), set()
    for i, u in enumerate(ids):
        for j in closed[i]:
            if j <= i:
                continue
            v = ids[j]
            if j in unsafe[i] and i in unsafe[j]:
                local_edges.add((i, j))
            if not (full_closed[u] <= full_closed[v] or full_closed[v] <= full_closed[u]):
                inherited_edges.add((i, j))
    assert local_edges <= inherited_edges
    whole_conflicts = [set() for _ in ids]
    for u, v in inherited_edges:
        whole_conflicts[u].add(v)
        whole_conflicts[v].add(u)
    inherited_cover = PRIMARY["minimum_cover"](masks(whole_conflicts)).bit_count()
    snapshot = len(panel["shadow"])
    assert inherited_cover >= snapshot
    cover = set(panel["shadow"])
    rank = range(len(ids))
    degree_key = lambda i: (len(closed[i]), i)
    orders = {
        "id": list(rank),
        "rcm": rcm_order(closed),
        "cover_first": sorted(cover) + sorted(set(rank) - cover, key=degree_key),
        "archived_order": panel["order"],
    }
    optimum, orders["optimal"] = exact_peak(unsafe)
    assert not feasible_below(closed, optimum - 1)
    runs = {name: replay(closed, unsafe, order) for name, order in orders.items()}
    assert optimum == runs["optimal"]["peak"] == min(r["peak"] for r in runs.values())
    assert runs["cover_first"]["distinct"] == runs["archived_order"]["distinct"] == snapshot
    fixed = [orders["id"], orders["id"][::-1], sorted(rank, key=degree_key),
             sorted(rank, key=lambda i: (-len(closed[i]), i))]
    assert [replay(closed, unsafe, order)["distinct"] for order in fixed] == panel["fixed"]
    return {
        "root": panel["root"], "ids": ids, "edges": panel["edges"],
        "inherited_conflicts": len(inherited_edges), "panel_conflicts": len(local_edges),
        "lost_edges": [[ids[u], ids[v]] for u, v in sorted(inherited_edges - local_edges)],
        "inherited_cover": inherited_cover, "snapshot": snapshot, "original_only": len(panel["opaque"]),
        "greedy": panel["greedy"], "deletion": len(panel["delete"]),
        "fixed_distinct": panel["fixed"], "excluded_peak_budget": optimum - 1, "runs": runs,
    }


def count_summary(panels):
    res = {"panels": len(panels)}
    for key in ("edges", "inherited_conflicts", "panel_conflicts", "inherited_cover",
                "snapshot", "original_only"):
        res[key] = sum(p[key] for p in panels)
    res["lost_conflicts"] = res["inherited_conflicts"] - res["panel_conflicts"]
    res["panels_losing_conflicts"] = sum(bool(p["lost_edges"]) for p in panels)
    res["panels_with_lower_cover"] = sum(p["inherited_cover"] > p["snapshot"] for p in panels)
    res["fixed_distinct"] = [sum(p["fixed_distinct"][i] for p in panels) for i in range(4)]
    res["best_per_panel_distinct"] = sum(min(p["fixed_distinct"]) for p in panels)
    res["peak_sum"] = {k: sum(p["runs"][k]["peak"] for p in panels) for k in POLICIES}
    res["peak_exact_hits"] = {k: sum(p["runs"][k]["peak"] == p["runs"]["optimal"]["peak"]
                                      for p in panels) for k in POLICIES}
    best_observed = [min(p["runs"][k]["peak"] for k in ("id", "rcm", "cover_first")) for p in panels]
    optimal = [p["runs"]["optimal"]["peak"] for p in panels]
    res["optimal_range"] = [min(optimal), max(optimal)]
    res["best_of_three_peak_sum"] = sum(best_observed)
    res["best_of_three_peak_hits"] = sum(a == b for a, b in zip(best_observed, optimal))
    res["worst_best_of_three_gap"] = max(a - b for a, b in zip(best_observed, optimal))
    return res


def overlap(panels):
    groups = [set(p["ids"]) for p in panels]
    pair_counts = [len(a & b) for a, b in combinations(groups, 2)]
    return {"memberships": sum(map(len, groups)), "unique_vertices": len(set.union(*groups)),
            "pairs": len(pair_counts), "nonempty_pairs": sum(k > 0 for k in pair_counts),
            "largest_intersection": max(pair_counts)}


def save_json(name, obj, compact=False):
    with (HERE / name).open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=None if compact else 2,
                  separators=(",", ":") if compact else None)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true",
                        help="recompute the two JSON records and compare them without writing")
    args = parser.parse_args()
    with gzip.open(ALPHA / "results.json.gz", "rt", encoding="utf-8") as stream:
        archive = json.load(stream)
    sources, results, all_panels = {}, {}, []
    controls = small_graph_control()
    for filename, name in SOURCE_NAMES.items():
        record = archive[filename]
        input_path = ALPHA / "inputs" / filename
        assert sha256(input_path.read_bytes()).hexdigest() == record["sha256"]
        graph = INDEPENDENT["read_graph"](input_path)
        full_closed = {v: neighbors | {v} for v, neighbors in graph.items()}
        panels = [analyze_panel(full_closed, p) for p in record["panels"]]
        assert len(panels) == 16
        for p in panels:
            members = set(p["ids"])
            p["intersections"] = {
                str(q["root"]): size for q in panels if q is not p
                if (size := len(members.intersection(q["ids"]))) > 0
            }
        results[name] = {"source": filename, "sha256": record["sha256"], "panels": panels}
        sources[name] = {**count_summary(panels), "overlap": overlap(panels)}
        all_panels.extend(panels)
        print(name, sources[name]["peak_sum"], flush=True)
    archive_hash = sha256((ALPHA / "results.json.gz").read_bytes()).hexdigest()
    summary = {"archive_sha256": archive_hash, "small_graph_control": controls,
               "sources": sources, "total": count_summary(all_panels)}
    for name, content in (("panels.json", results), ("summary.json", summary)):
        if args.verify:
            expected = json.loads((HERE / name).read_text(encoding="utf-8"))
            if expected != content:
                raise SystemExit(f"Archived results differ from recomputation in {name}")
        else:
            save_json(name, content, compact=(name == "panels.json"))
    if args.verify:
        print("Verified panels.json and summary.json for all 64 panels.")


if __name__ == "__main__":
    main()

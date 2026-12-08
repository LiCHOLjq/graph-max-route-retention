"""Exact joint experiment on all connected unlabeled simple graphs through order five."""

import argparse
import itertools
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path


def canonical_graphs(n):
    """Use the smallest MSB-first upper-triangle adjacency string in each orbit."""
    edges = list(itertools.combinations(range(n), 2))
    index = {edge: 1 << (len(edges) - i - 1) for i, edge in enumerate(edges)}
    permutations = list(itertools.permutations(range(n)))
    seen = set()
    for mask in range(1 << len(edges)):
        if mask in seen:
            continue
        active = [(u, v) for u, v in edges if mask & index[u, v]]
        for perm in permutations:
            new_mask = sum(index[tuple(sorted((perm[u], perm[v])))] for u, v in active)
            seen.add(new_mask)
        neighborhoods = [{v} for v in range(n)]
        for u, v in active:
            neighborhoods[u].add(v)
            neighborhoods[v].add(u)
        reachable = {0}
        for _ in range(n - 1):
            reachable = set.union(*(neighborhoods[v] for v in reachable))
        if len(reachable) == n:
            yield mask, neighborhoods


def feature_models(neighborhoods):
    n = len(neighborhoods)
    degree = [len(row) - 1 for row in neighborhoods]
    return {
        "constant": [(0,) for _ in range(n)],
        "id_parity": [(v % 2,) for v in range(n)],
        "degree_neighbor_parity": [
            (degree[v], sum(degree[u] for u in neighbors if u != v) % 2)
            for v, neighbors in enumerate(neighborhoods)
        ],
        "unique_id": [(v,) for v in range(n)],
    }


def route_metrics(neighborhoods, features, order):
    """For the closed-neighborhood synchronous layer, exactly count peak and edits."""
    rank = {u: i for i, u in enumerate(order)}
    n_channels = len(features[0])
    loads = Counter()
    edits = 0
    for row in neighborhoods:
        for c in range(n_channels):
            value = max(features[u][c] for u in row)
            candidates = [u for u in row if features[u][c] == value]
            winner = min(candidates, key=rank.__getitem__)
            # Independent score/tie computation by a strict-improvement scan.
            ordered_row = [u for u in order if u in row]
            check = ordered_row[0]
            for u in ordered_row[1:]:
                if features[u][c] > features[check][c]:
                    check = u
            assert winner == check
            edits += winner != min(candidates)
            loads[winner, c] += 1
    assert sum(loads.values()) == len(neighborhoods) * n_channels
    return max(loads.values()), edits


def unsafe_masks(neighborhoods, priority=None):
    """Directed donor->reader dependencies for universal named-original reads."""
    if priority is not None:
        rank = {v: i for i, v in enumerate(priority)}
    masks = []
    for u, donors in enumerate(neighborhoods):
        locally_last = priority is None or all(rank[s] <= rank[u] for s in donors)
        unsafe = [
            v for v in donors if v != u and (not locally_last or not donors <= neighborhoods[v])
        ]
        masks.append(sum(1 << v for v in unsafe))
    return tuple(masks)


def slots(execution, unsafe):
    """After the current read, reuse expired slots before saving the current row."""
    n = len(execution)
    pending = (1 << n) - 1
    peak = 0
    for u in execution:
        pending ^= 1 << u
        peak = max(peak, sum(not (pending & (1 << v)) and bool(mask & pending)
                             for v, mask in enumerate(unsafe)))
    # Verify independently by reconstructing a last reader and a half-open lifetime.
    last = [max((j for j, v in enumerate(execution) if unsafe[u] & (1 << v)), default=-1)
            for u in execution]
    replay = max(sum(start <= cut < stop for start, stop in enumerate(last)) for cut in range(n))
    assert replay == peak
    return peak


def verify_binary(neighborhoods, orders):
    """Independently test the per-edge iff and the complete fixed-plan replay."""
    n = len(neighborhoods)
    counts = Counter()
    for priority in orders:
        rank = {v: i for i, v in enumerate(priority)}
        rule = unsafe_masks(neighborhoods, priority)
        unexpected_reads = set()
        for values in itertools.product(range(2), repeat=n):
            outputs = [max(values[u] for u in row) for row in neighborhoods]
            winners = [min((u for u in row if values[u] == outputs[v]), key=rank.__getitem__)
                       for v, row in enumerate(neighborhoods)]
            for v, row in enumerate(neighborhoods):
                for u in row - {v}:
                    # Isolate one already-written donor while all others yield originals.
                    winner = max(row, key=lambda s: (outputs[u] if s == u else values[s], -rank[s]))
                    result = outputs[u] if winner == u else values[winner]
                    if winner != winners[v] or result != outputs[v]:
                        unexpected_reads.add((u, v))
            if n <= 4:
                for execution in orders:
                    stored = list(values)
                    actual_winners = [None] * n
                    updated = set()
                    for v in execution:
                        def read(u):
                            if u in updated and rule[u] & (1 << v):
                                return values[u]
                            return stored[u]

                        chosen = max(neighborhoods[v], key=lambda u: (read(u), -rank[u]))
                        actual_winners[v] = chosen
                        stored[v] = read(chosen)
                        updated.add(v)
                    assert stored == outputs and actual_winners == winners
                    counts["complete_binary_sweeps"] += 1
        predicted = {(u, v) for u in range(n) for v in range(n) if rule[u] & (1 << v)}
        assert unexpected_reads == predicted
        counts["directed_edge_priority_tests"] += sum(len(row) - 1 for row in neighborhoods)
        counts["edge_cases_with_binary_counterexample"] += len(predicted)
    return counts


def frontier(points):
    """Return all undominated (slots, peak, edits) operating points."""
    points = sorted(set(points))
    kept = []
    for s, p, d in points:
        if not any(sp <= s and pp <= p and dp <= d for sp, pp, dp in kept):
            kept.append((s, p, d))
    return kept


def explore(neighborhoods, mask):
    n = len(neighborhoods)
    orders = list(itertools.permutations(range(n)))

    @lru_cache(maxsize=None)
    def slots_for_graph(unsafe):
        return tuple(slots(execution, unsafe) for execution in orders)

    tagged = slots_for_graph(unsafe_masks(neighborhoods))
    physical = [slots_for_graph(unsafe_masks(neighborhoods, priority)) for priority in orders]
    direct_best = [min(profile) for profile in physical]
    result = {"n": n, "upper_adjacency_mask": mask, "features": {}}
    for name, features in feature_models(neighborhoods).items():
        route = [route_metrics(neighborhoods, features, priority) for priority in orders]
        route_opt = min(route)
        s_tag, s_direct = min(tagged), min(direct_best)
        peak_all = [i for i, metrics in enumerate(route) if metrics[0] == route_opt[0]]
        route_all = [i for i, metrics in enumerate(route) if metrics == route_opt]
        p_tag = min(tagged[i] for i in route_all)
        p_direct = min(direct_best[i] for i in route_all)
        sharing_direct = min(physical[i][i] for i in route_all)
        # For distinct orders, each fixed priority admits a minimum-slot execution;
        # all its other execution choices are dominated. All pairs are charged above.
        tag_ind = [(s_tag, *r) for r in route]
        tag_shared = [(s, *r) for s, r in zip(tagged, route)]
        direct_ind = [(s, *r) for s, r in zip(direct_best, route)]
        direct_shared = [(physical[i][i], *r) for i, r in enumerate(route)]

        def witness(slot_costs):
            i = min(route_all, key=lambda idx: slot_costs[idx])
            j = min(range(len(orders)), key=lambda idx: physical[i][idx])
            return {"priority": orders[i], "execution": orders[j], "slots": physical[i][j]}

        result["features"][name] = {
            "route_peak_edits_lex_opt": route_opt,
            "tagged_min_slots": s_tag,
            "direct_min_slots": s_direct,
            "tagged_same_order_slots_at_route_opt": p_tag,
            "direct_free_slots_at_route_opt": p_direct,
            "direct_same_order_slots_at_route_opt": sharing_direct,
            "direct_free_slots_at_minimum_peak": min(direct_best[i] for i in peak_all),
            "direct_free_route_at_minimum_slots": min(route[i] for i in range(len(orders))
                                                      if direct_best[i] == s_direct),
            "direct_route_opt_witness": witness(direct_best),
            "frontiers": {"tagged_free": frontier(tag_ind), "tagged_shared": frontier(tag_shared),
                          "direct_free": frontier(direct_ind), "direct_shared": frontier(direct_shared)},
        }
    result["checked"] = dict(verify_binary(neighborhoods, orders))
    return result


def summarize(graphs):
    total, by_feature, graph_hits = Counter(), {}, {}
    checked = Counter()
    for graph in graphs:
        checked.update(graph["checked"])
        per_graph = set()
        for name, r in graph["features"].items():
            tagged = r["tagged_min_slots"]
            direct = r["direct_min_slots"]
            peaks = r["direct_free_slots_at_minimum_peak"]
            at_route = r["direct_free_slots_at_route_opt"]
            gaps = {
                "tagged_same_order_gap": r["tagged_same_order_slots_at_route_opt"] - tagged,
                "direct_route_vs_direct_min_gap": at_route - direct,
                "direct_peak_vs_direct_min_gap": peaks - direct,
                "direct_retention_after_peak_gap": at_route - peaks,
                "direct_vs_tagged_at_route_opt_gap": at_route - tagged,
                "direct_same_vs_free_at_route_opt_gap": r["direct_same_order_slots_at_route_opt"] - at_route,
            }
            assert min(gaps.values()) >= 0
            for group in (total, by_feature.setdefault(name, Counter())):
                group["cases"] += 1
                group["tagged_slots_at_route_opt_sum"] += tagged
                group["direct_slots_at_route_opt_sum"] += at_route
                for key, g in gaps.items():
                    group[key + "_cases"] += int(g > 0)
                    group[key + "_sum"] += g
            per_graph.update(key for key, g in gaps.items() if g > 0)
        for key in per_graph:
            graph_hits[key] = graph_hits.get(key, 0) + 1
    return {"all": dict(total), "by_feature": by_feature, "graphs_with_any_positive_gap": graph_hits,
            "validation": checked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    graphs = []
    for n, expected in [(2, 1), (3, 2), (4, 6), (5, 21)]:
        cases = list(canonical_graphs(n))
        assert len(cases) == expected
        graphs.extend(explore(neighborhoods, mask) for mask, neighborhoods in cases)
    data = {
        "universe": "Canonical connected simple graphs n=2..5; MSB-first lexicographic upper triangle",
        "neighbors": "Closed undirected neighborhoods",
        "feature_channels": {"constant": "0", "id_parity": "id mod 2",
                             "degree_neighbor_parity": "degree; sum of open-neighbor degrees mod 2",
                             "unique_id": "vertex id"},
        "priority": "Early source wins ties; reference is ascending canonical vertex id",
        "peak": "Maximum writes to a (source, channel) address",
        "slots": "Reusable universal original-value slots; release after final read and before own save",
        "direct": "Return physical input row; allow updated u only if N[u] subset N[v] and u last in N[u]",
        "tagged": "Read original winner tags; any contained updated neighborhood is permitted",
        "frontier_tuple": ["reusable slots", "write peak", "winner edits vs reference"],
        "aggregate": summarize(graphs),
        "graphs": graphs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps(data["aggregate"], sort_keys=True))


if __name__ == "__main__":
    main()

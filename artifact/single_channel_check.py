"""Verify one-channel hardness from simple graphs, binary features and full replay.

Run from the artifact directory:
    python single_channel_check.py --out results/single_channel_check.json
    python single_channel_check.py --closed --out results/single_channel_closed.json
"""

import argparse
from collections import Counter
from functools import lru_cache
from itertools import combinations, permutations
import json
from pathlib import Path


CAP = 6


def construct(n, edges, closed=False):
    """Numeric IDs encode the reference marker, gate, vertex order."""
    vertex_start = n + len(edges)
    source_count = vertex_start + n
    adjacency = [[] for _ in range(source_count)]
    features = [1] * source_count

    def add_vertex(feature, neighbors):
        vertex = len(features)
        features.append(feature)
        adjacency.append(list(neighbors))
        for neighbor in neighbors:
            adjacency[neighbor].append(vertex)
        return vertex

    for gate, edge in enumerate(edges, start=n):
        for endpoint in edge:
            add_vertex(0, (endpoint, gate))
            add_vertex(0, (endpoint, gate))
            add_vertex(0, (gate, vertex_start + endpoint))
        if not closed:
            add_vertex(1, (gate,))

    for marker in range(n):
        vertex = vertex_start + marker
        add_vertex(0, (marker, vertex))
        # A source wins its own cell in the closed construction.
        for leaf in range(4 if closed else 5):
            add_vertex(int(not closed and leaf == 0), (marker,))
        if not closed:
            add_vertex(1, (vertex,))

    center = add_vertex(int(closed), ())
    for leaf in range(CAP - int(closed)):
        add_vertex(int(not closed and leaf == 0), (center,))
    return adjacency, features, source_count, center


def extract_ties(adjacency, features, closed=False):
    """Extract winning sets for every receiver, including the extra vertices."""
    if set(features) != {0, 1}:
        raise ValueError("Expected both binary feature values")
    pairs = Counter()
    forced = Counter()
    for receiver, neighbors in enumerate(adjacency):
        if not neighbors or receiver in neighbors or len(set(neighbors)) != len(neighbors):
            raise ValueError("Expected a loop-free, simple graph with positive degrees")
        if any(receiver not in adjacency[v] for v in neighbors):
            raise ValueError("Missing reverse edge")
        candidates = neighbors + [receiver] if closed else neighbors
        maximum = max(features[v] for v in candidates)
        winners = tuple(sorted(v for v in candidates if features[v] == maximum))
        if len(winners) == 1:
            forced[winners[0]] += 1
        elif len(winners) == 2:
            pairs[winners] += 1
        else:
            raise ValueError("Unexpected size of maximum set")
    return pairs, forced


def minimum_edits(source_count, pairs, forced):
    """Exact suffix DP over the contested sources, independent of cover choices."""
    if max(forced.values()) > CAP:
        raise ValueError("Compulsory load exceeds cap")
    neighbors = [[] for _ in range(source_count)]
    for (a, b), count in pairs.items():
        neighbors[a].append((1 << b, count, 0))
        neighbors[b].append((1 << a, count, count))
    choices = {}

    @lru_cache(maxsize=None)
    def solve(mask):
        if mask == 0:
            return 0
        best = float("inf")
        for vertex, incident in enumerate(neighbors):
            bit = 1 << vertex
            if not mask & bit:
                continue
            load = forced[vertex]
            edits = 0
            for neighbor_bit, count, cost in incident:
                if mask & neighbor_bit:
                    load += count
                    edits += cost
            if load <= CAP:
                total = edits + solve(mask ^ bit)
                if total < best:
                    best = total
                    choices[mask] = vertex
        return best

    mask = (1 << source_count) - 1
    optimum = solve(mask)
    if optimum == float("inf"):
        raise ValueError("The constructed instance has no feasible order")
    order = []
    while mask:
        vertex = choices[mask]
        order.append(vertex)
        mask ^= 1 << vertex
    return optimum, order


def replay(adjacency, features, order, closed=False):
    if sorted(order) != list(range(len(features))):
        raise ValueError("Invalid full source order")
    rank = {v: i for i, v in enumerate(order)}
    loads = Counter()
    edits = 0
    for receiver, neighbors in enumerate(adjacency):
        if closed:
            neighbors = [receiver, *neighbors]
        winner = max(neighbors, key=lambda v: (features[v], -rank[v]))
        reference = max(neighbors, key=lambda v: (features[v], -v))
        loads[winner] += 1
        edits += winner != reference
    return max(loads.values()), edits


def check_case(n, edges, closed=False):
    graph, features, active, center = construct(n, edges, closed)
    pairs, forced = extract_ties(graph, features, closed)
    assert all(b < active for a, b in pairs)
    assert all(forced[v] == (5 if v < n else 1) for v in range(active))
    assert forced[center] == CAP
    auxiliary = list(range(active, len(graph)))
    optimum, order = minimum_edits(active, pairs, forced)
    peak, edits = replay(graph, features, order + auxiliary, closed)

    # The cover enumeration reads only the small input graph.
    covers = [mask for mask in range(1 << n)
              if all((mask & (1 << a)) or (mask & (1 << b)) for a, b in edges)]
    cover_size = min(mask.bit_count() for mask in covers)
    expected = 5 * len(edges) + cover_size
    assert optimum == edits == expected and peak == CAP

    # Audit the constructive converse for every cover, even if it is nonminimum.
    for mask in covers:
        selected = [v for v in range(n) if mask & (1 << v)]
        unselected = [v for v in range(n) if not mask & (1 << v)]
        after = {v: [] for v in selected}
        for gate, edge in enumerate(edges, start=n):
            first = min(v for v in edge if mask & (1 << v))
            after[first].append(gate)
        vertex_start = n + len(edges)
        witness = []
        for v in selected:
            witness.append(vertex_start + v)
            witness.extend(after[v])
        witness.extend(range(n))
        witness.extend(vertex_start + v for v in unselected)
        score = replay(graph, features, witness + auxiliary, closed)
        assert score == (CAP, 5 * len(edges) + len(selected))

    count = 0
    if n == 2:
        feasible_costs = []
        for perm in permutations(range(active)):
            measured, cost = replay(graph, features, list(perm) + auxiliary, closed)
            count += 1
            if measured <= CAP:
                feasible_costs.append(cost)
        assert min(feasible_costs) == optimum
    return {
        "n": n, "edges": edges, "cover_number": cover_size,
        "graph_vertices": len(graph), "graph_edges": sum(map(len, graph)) // 2,
        "optimal_edits": optimum, "replayed_peak": peak, "active_order": order,
        "constructive_covers_replayed": len(covers), "orders_enumerated": count,
    }


def run(closed=False):
    if not __debug__:
        raise RuntimeError("Run without -O so that all verification assertions are active")
    cases = []
    for n in (2, 3, 4):
        candidates = list(combinations(range(n), 2))
        for mask in range(1 << len(candidates)):
            edges = [edge for i, edge in enumerate(candidates) if mask & (1 << i)]
            cases.append(check_case(n, edges, closed))
    return {
        "status": "pass", "cap": CAP,
        "scope": "All labeled simple graphs on 2, 3 and 4 vertices. One binary feature, all vertices receivers.",
        "order_format": "Numeric IDs are assigned to markers, gates, original vertices, then auxiliaries. Append remaining auxiliary IDs in ascending order to each active_order.",
        "instances": len(cases),
        "instances_by_n": dict(Counter(row["n"] for row in cases)),
        "graph_vertices": sum(row["graph_vertices"] for row in cases),
        "graph_edges": sum(row["graph_edges"] for row in cases),
        "constructive_covers_replayed": sum(row["constructive_covers_replayed"] for row in cases),
        "exhaustive_permutation_cases": sum(row["orders_enumerated"] > 0 for row in cases),
        "orders_enumerated": sum(row["orders_enumerated"] for row in cases),
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closed", action="store_true", help="Include the receiver in each reduction.")
    parser.add_argument("--out", type=Path, help="write the full per-instance report")
    args = parser.parse_args()
    report = run(args.closed)
    if args.closed:
        report["scope"] += " Closed neighborhoods with four private zero leaves per marker."
    if args.out:
        args.out.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=2))

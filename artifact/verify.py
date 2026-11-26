"""Independent order and routing oracles for max-pooling winner loads."""

import argparse
import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow


def independent_peak(n, edges):
    """Minimum maximum load with a free winner choice per row and channel."""
    peak = 0
    for channel in edges:
        forced = Counter()
        groups = Counter()
        for group in channel:
            if len(group) == 1:
                forced[group[0]] += 1
            else:
                groups[tuple(sorted(group))] += 1
        if not groups:
            peak = max(peak, max(forced.values(), default=0))
            continue
        vertices = set(forced).union(v for group in groups for v in group)
        lower = max(peak, max(forced.values(), default=0),
                    (len(channel) + len(vertices) - 1) // len(vertices))
        # A feasible assignment bounds the capacity search from above.
        loads = forced.copy()
        for group, count in groups.items():
            for _ in range(count):
                loads[min(group, key=loads.__getitem__)] += 1
        upper = max(peak, max(loads.values()))
        if upper == lower:
            peak = upper
            continue
        offset = len(groups) + 1
        ids = {v: offset + i for i, v in enumerate(sorted(vertices))}
        sink = offset + len(vertices)
        src, dst, cap = [], [], []
        for i, (group, count) in enumerate(groups.items(), 1):
            src.append(0)
            dst.append(i)
            cap.append(count)
            for vertex in group:
                src.append(i)
                dst.append(ids[vertex])
                cap.append(count)
        arc_from = np.array(src + list(ids.values()))
        arc_to = np.array(dst + [sink] * len(ids))
        demand = sum(groups.values())
        while lower < upper:
            mid = (lower + upper) // 2
            capacity = cap + [mid - forced[v] for v in ids]
            network = coo_matrix((capacity, (arc_from, arc_to)),
                                 shape=(sink + 1, sink + 1)).tocsr()
            if maximum_flow(network, 0, sink).flow_value == demand:
                upper = mid
            else:
                lower = mid + 1
        peak = lower
    return peak


def order_peak(order, edges):
    ranks = {v: i for i, v in enumerate(order)}
    peak = 0
    for channel in edges:
        loads = Counter(min(group, key=ranks.__getitem__) for group in channel)
        peak = max(peak, max(loads.values(), default=0))
    return peak


def explicit_independent(edges):
    peak = 0
    for channel in edges:
        optimum = min(max(Counter(selection).values(), default=0)
                      for selection in itertools.product(*channel))
        peak = max(peak, optimum)
    return peak


def certificate_value(vertices, edges, precedence=()):
    vertices = set(vertices)
    worst_channel = dict.fromkeys(vertices, 0)
    for channel in edges:
        degrees = Counter(v for group in channel if vertices.issuperset(group)
                          for v in group)
        for v in vertices:
            worst_channel[v] = max(worst_channel[v], degrees[v])
    non_sources = {v for u, v in precedence if u in vertices and v in vertices}
    return min((value for v, value in worst_channel.items() if v not in non_sources),
               default=0)


def compatible(order, precedence):
    rank = {v: i for i, v in enumerate(order)}
    return all(rank[a] < rank[b] for a, b in precedence)


def actual_pool_groups(features, neighborhoods):
    return [[tuple(v for v in row if features[v][c] == max(features[w][c] for w in row))
             for row in neighborhoods] for c in range(len(features[0]))]


def competing_channels(c_count, group_size):
    """Realize group-plus-leaf edges with a private off-channel winner per row."""
    ordinary = c_count * group_size
    features = [[1] * c_count for _ in range(ordinary)]
    neighbors = []
    for c in range(c_count):
        core = tuple(range(c * group_size, (c + 1) * group_size))
        for leaf in range(ordinary):
            if leaf in core:
                continue
            guard = [2] * c_count
            guard[c] = 0
            neighbors.append((*core, leaf, len(features)))
            features.append(guard)
    return features, neighbors


def run_checks():
    from solver import optimize

    checked = Counter()
    permutations = 0
    independent_enumerated = 0

    def check(kind, n, edges, exhaustive=True, free=True, precedence=()):
        nonlocal permutations, independent_enumerated
        order, value, witness, certificate = optimize(n, edges, precedence)
        assert sorted(order) == list(range(n))
        assert compatible(order, precedence)
        assert set(witness) <= set(order)
        assert certificate_value(witness, edges, precedence) == value == certificate
        assert order_peak(order, edges) == value
        if exhaustive:
            scores = [order_peak(p, edges) for p in itertools.permutations(range(n))
                      if compatible(p, precedence)]
            permutations += len(scores)
            assert value == min(scores), (n, edges, value, min(scores))
        relaxed = independent_peak(n, edges)
        assert relaxed <= value
        if free:
            assert explicit_independent(edges) == relaxed
            independent_enumerated += 1
        checked[kind] += 1
        return int(value), relaxed

    # Enumerate every simple one-channel hypergraph on 3 sources, and every
    # pair of simple channel hypergraphs on 2 sources, including empty channels.
    for n, nc in ((3, 1), (2, 2)):
        subsets = [s for j in range(1, n + 1)
                   for s in itertools.combinations(range(n), j)]
        channels = [[s for i, s in enumerate(subsets) if (mask >> i) & 1]
                    for mask in range(1 << len(subsets))]
        for instance in itertools.product(channels, repeat=nc):
            check(f"all_simple_n{n}_c{nc}", n, list(instance))

    rng = random.Random(20261124)
    for i in range(50):
        n, nc = 2 + i % 5, 1 + i % 4
        rows = [[tuple(sorted(rng.sample(range(n), rng.randint(1, n))))
                 for _ in range(1 + i % 5)] for _ in range(nc)]
        check("random_multihypergraphs", n, rows)
    for i in range(36):
        n, nc = 2 + i % 6, 1 + i % 4
        features = [[rng.randrange(3) for _ in range(nc)] for _ in range(n)]
        neighbors = [rng.sample(range(n), rng.randint(1, n)) for _ in range(2 + i % 5)]
        check("random_realizable_graph_features", n, actual_pool_groups(features, neighbors))

    for i in range(40):
        n, nc = 2 + i % 6, 1 + i % 3
        features = [[rng.randrange(2) for _ in range(nc)] for _ in range(n)]
        adj = [rng.sample(range(n), rng.randint(1, n)) for _ in range(3 + i % 4)]
        edges = actual_pool_groups(features, adj)
        reference = rng.sample(range(n), n)
        precedence = [(u, v) for u, v in itertools.combinations(reference, 2)
                      if rng.random() < (i % 4 + 1) / 4]
        check("random_precedence", n, edges, precedence=precedence)

    # The fixed-winner constraints can force the center of a star to go first.
    ties = [[(0, j) for j in range(1, 6)]]
    constrained, _ = check("forced_winner_star", 6, ties, precedence=ties[0])
    assert constrained == 5

    gaps = []
    for nc, size in ((2, 2), (2, 4), (3, 3), (4, 4)):
        features, neighbors = competing_channels(nc, size)
        edges = actual_pool_groups(features, neighbors)
        n = len(features)
        shared, free = check("realizable_opposing_channels", n, edges,
                             exhaustive=n <= 8, free=n <= 8)
        private = []
        for c, channel in enumerate(edges):
            # Place the leaves before this channel's core. The control's
            # objective is >=1 because its nonempty rows must have a winner.
            core = list(range(c * size, (c + 1) * size))
            order = [v for v in range(n) if v not in core] + core
            private.append(order_peak(order, [channel]))
        assert max(private) == free == 1 and shared == (nc - 1) * size
        gaps.append(dict(channels=nc, ordinary_sources=nc*size, sources=n, rows=len(neighbors),
                         shared_peak=shared, separate_order_peak=max(private), free_peak=free))

    shared, free = check("identical_neighborhoods", 4, [[(0, 1, 2, 3)] * 12], free=False)
    assert (shared, free) == (12, 3)
    # Greedy takes 0,2,3,2. A feasible non-greedy assignment takes 1,0,3,2.
    routes = [[(0, 1), (0, 2), (0, 3), (2, 3)]]
    check("greedy_routing_gap", 4, routes)
    return dict(check_counts=dict(checked), total_cases=sum(checked.values()),
                permutations_scored=permutations, free_enumeration_cases=independent_enumerated,
                realized_shared_separate_gaps=gaps, repeated_neighborhood_peak=[shared, free],
                scipy=scipy.__version__, solver_sha256=hashlib.sha256(
                    Path(__file__).with_name("solver.py").read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).with_name("oracle_checks.json"))
    args = parser.parse_args()
    result = run_checks()
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))

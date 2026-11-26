"""Independent finite check of the reduction from restricted exact 3-cover.

Run: python hardness_check.py --out results/hardness.json
Every simple cubic 3-uniform family on six labelled elements is checked.
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np


def reduction(triples, channels):
    adj, values = [], []

    def vertex(value):
        adj.append([])
        values.append(np.broadcast_to(value, (channels,)).copy())
        return len(adj) - 1

    def connect(a, b):
        adj[a].append(b)
        adj[b].append(a)

    hub = vertex(1)
    leaves = [vertex(1) for _ in triples]
    sources = [hub, *leaves]
    for leaf, triple in zip(leaves, triples):
        for channel in triple:
            private_value = np.full(channels, 2)
            private_value[channel] = 0
            private = vertex(private_value)
            sources.append(private)
            receiver = vertex(0)
            for node in (hub, leaf, private):
                connect(node, receiver)
    satellites = []
    for src in sources:
        satellite = vertex(1)
        satellites.append(satellite)
        connect(src, satellite)
    sentinel = vertex(1)
    for value in range(3):
        connect(sentinel, vertex(value))
    return adj, np.stack(values), leaves, satellites, sentinel


def check_family(triples, channels):
    adj, features, leaves, satellites, sentinel = reduction(triples, channels)
    n = len(adj)
    # Derive all top sets from actual features for *both* directions.
    top_sets = []
    observed_pairs = []
    for neighbors in adj:
        candidates = np.array(sorted(neighbors))
        scores = features[candidates]
        maxima = scores.max(axis=0)
        for c in range(channels):
            top = candidates[scores[:, c] == maxima[c]]
            assert 1 <= len(top) <= 2
            top_sets.append((top[0], top[-1]))
            if len(top) == 2:
                observed_pairs.append(tuple(top))
    assert sorted(observed_pairs) == sorted((0, leaf) for leaf in leaves for _ in range(3))
    top_a, top_b = np.asarray(top_sets).T
    cell_channel = np.tile(np.arange(channels), n)
    assert set(np.unique(features)) == {0, 1, 2}
    best = len(top_sets)
    cover_size = len(leaves)
    for mask in range(1 << len(leaves)):
        selected = [i for i in range(len(leaves)) if mask >> i & 1]
        ranks = np.arange(n)
        for i in selected:
            ranks[leaves[i]] = leaves[i] - n  # Stable order within selected leaves.
        actual = np.where(ranks[top_a] <= ranks[top_b], top_a, top_b)
        load = np.bincount(actual * channels + cell_channel, minlength=n * channels)
        load = load.reshape(n, channels)
        changes = int(np.count_nonzero(actual != top_a))
        coverage = np.bincount([c for i in selected for c in triples[i]], minlength=channels)
        assert np.array_equal(load[0], 4 - coverage)
        assert np.all(load[satellites] == 1) and np.all(load[sentinel] == 3)
        peak = int(load.max())
        assert peak == (3 if coverage.min() else 4)
        assert changes == 3 * len(selected)
        if peak == 3:
            best = min(best, changes)
        if coverage.min():
            cover_size = min(cover_size, len(selected))
    assert best == 3 * cover_size
    return best, n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/hardness.json"))
    args = parser.parse_args()
    channels = 6
    examples, hist = {}, {}
    triples = list(combinations(range(channels), 3))
    for family in combinations(triples, channels):
        occurrences = [element for triple in family for element in triple]
        if any(occurrences.count(c) != 3 for c in range(channels)):
            continue
        best, n = check_family(family, channels)
        # Independent exact-cover criterion: a complementary pair of triples.
        exact = any(set(a).isdisjoint(b) for a, b in combinations(family, 2))
        assert (best == channels) == exact
        label = "yes" if exact else "no"
        hist[best] = hist.get(best, 0) + 1
        examples.setdefault(label, {"triples": family, "minimum_changed_rows": best})
    cases = sum(hist.values())
    result = {
        "source_problem": "RXC3, Gonzalez (1985), Appendix A",
        "source_doi": "10.1016/0304-3975(85)90224-5",
        "scope": "All distinct simple 3-uniform, 3-regular families on six labelled elements; every subset of the six triple leaves placed before the hub.",
        "six_element_families": cases,
        "distinct_priority_effects_checked": cases * 2**channels,
        "vertices_per_graph": n,
        "channels": channels,
        "feature_alphabet": [0, 1, 2],
        "orientation": "undirected, evaluate every nonisolated receiver, no loops",
        "tie_graph": "star (three occurrences of each hub-leaf pair)",
        "reference_peak": 4,
        "optimal_peak": 3,
        "histogram_minimum_changed_rows": hist,
        "examples": examples,
    }
    out = json.dumps(result, indent=2) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()

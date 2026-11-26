"""Minimum changes for a star of pairwise ties, with compulsory singleton loads.

Run this file to cross-check the dynamic program against explicit priority orders.
"""

import argparse
from collections import Counter
from itertools import combinations, permutations
import json
from pathlib import Path
from random import Random


def star_order(cells, reference, hub, cap):
    """Return (edit count, full order), or None if the cap is infeasible.

    cells[c] lists the nonempty candidate sets in channel c. Every pair
    must contain hub. A singleton can name any source in the reference.
    """
    rank = {v: i for i, v in enumerate(reference)}
    if len(rank) != len(reference) or hub not in rank or cap < 0:
        raise ValueError("Expected a permutation including the hub and a nonnegative cap")
    channels = len(cells)
    fixed = {v: [0] * channels for v in reference}
    pairs = {}
    for c, column in enumerate(cells):
        for group in column:
            if any(v not in rank for v in group):
                raise ValueError("Unknown candidate")
            if len(group) == 1:
                fixed[group[0]][c] += 1
            elif len(group) == 2 and hub in group and group[0] != group[1]:
                leaf = group[1] if group[0] == hub else group[0]
                if leaf not in pairs:
                    pairs[leaf] = [0] * channels
                pairs[leaf][c] += 1
            else:
                raise ValueError("Expected a singleton or a hub-leaf pair")
    if any(count > cap for row in fixed.values() for count in row):
        return None

    # Each state records the used hub capacity. Leaf loads close immediately.
    budget = [cap - count for count in fixed[hub]]
    values = {(0,) * channels: 0}
    history = []
    for leaf, weights in pairs.items():
        may_go_first = all(a + f <= cap for a, f in zip(weights, fixed[leaf]))
        reference_first = rank[leaf] < rank[hub]
        edits = sum(weights)
        next_values, predecessor = {}, {}
        for state, value in values.items():
            for leaf_first in (True, False):
                if leaf_first:
                    if not may_go_first:
                        continue
                    target = state
                else:
                    target = tuple(a + b for a, b in zip(state, weights))
                    if any(x > upper for x, upper in zip(target, budget)):
                        continue
                cost = value if reference_first == leaf_first else value + edits
                if target not in next_values or cost < next_values[target]:
                    next_values[target] = cost
                    predecessor[target] = state, leaf_first
        if not next_values:
            return None
        history.append((leaf, predecessor))
        values = next_values

    state = min(values, key=values.get)
    optimum = values[state]
    early = set()
    for leaf, predecessor in reversed(history):
        state, leaf_first = predecessor[state]
        if leaf_first:
            early.add(leaf)
    order = [v for v in reference if v in early] + [hub]
    order.extend(v for v in reference if v not in early and v != hub)
    return optimum, order


def score(cells, order, reference):
    pos = {v: i for i, v in enumerate(order)}
    ref = {v: i for i, v in enumerate(reference)}
    loads, edits = Counter(), 0
    for c, groups in enumerate(cells):
        for group in groups:
            winner = min(group, key=pos.__getitem__)
            loads[winner, c] += 1
            edits += winner != min(group, key=ref.__getitem__)
    return max(loads.values(), default=0), edits


def check():
    rng = Random(93281)
    checks = infeasible = 0
    for trial in range(48):
        n = 2 + trial % 5
        reference = rng.sample(range(n), n)
        hub = rng.randrange(n)
        leaves = [i for i in range(n) if i != hub]
        cells = []
        for _ in range(1 + trial % 3):
            groups = [(rng.randrange(n),) for _ in range(rng.randint(0, 5))]
            groups += [(hub, rng.choice(leaves)) for _ in range(rng.randint(0, 7))]
            cells.append(groups)
        scores = [score(cells, order, reference) for order in permutations(reference)]
        for cap in range(7):
            expected = min((d for p, d in scores if p <= cap), default=None)
            actual = star_order(cells, reference, hub, cap)
            if expected is None:
                assert actual is None
                infeasible += 1
            else:
                cost, order = actual
                peak, changes = score(cells, order, reference)
                assert set(order) == set(reference) and len(order) == n
                assert peak <= cap and changes == cost == expected
            checks += 1

    # The reduction gives compulsory load one at the hub; each selected
    # triple contributes one moved cell in each of its three channels.
    hist = Counter()
    triples = list(combinations(range(6), 3))
    for family in combinations(triples, 6):
        count = Counter(c for triple in family for c in triple)
        if len(count) != 6 or min(count.values()) != 3:
            continue
        reference = list(range(7))
        cells = [[(v,) for v in reference] +
                 [(0, i + 1) for i, triple in enumerate(family) if c in triple]
                 for c in range(6)]
        cost, order = star_order(cells, reference, 0, 3)
        peak, edits = score(cells, order, reference)
        has_cover = any(set(a).isdisjoint(b) for a, b in combinations(family, 2))
        assert peak <= 3 and edits == cost == (6 if has_cover else 9)
        hist[cost] += 1
    assert hist == {6: 300, 9: 30}
    return dict(seed=93281, random_instances=48, cap_checks=checks,
                infeasible_cap_checks=infeasible, cover_histogram=dict(sorted(hist.items())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = json.dumps(check(), indent=2) + "\n"
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    print(report, end="")

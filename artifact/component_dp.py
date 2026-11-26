"""Factor the exact minimum-edit problem by contested-source components."""

from collections import Counter, defaultdict
from functools import lru_cache


def grouped(edges):
    groups = defaultdict(Counter)
    for channel, column in enumerate(edges):
        for cell in column:
            g = tuple(sorted(cell))
            if not g or len(set(g)) != len(g):
                raise ValueError("Each cell needs a nonempty set of source IDs")
            groups[g][channel] += 1
    return groups


def decompose(groups):
    """Return (vertices, contested groups) components, and singleton offsets."""
    parent = {}
    offsets = defaultdict(Counter)

    def root(v):
        parent.setdefault(v, v)
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for g, counts in groups.items():
        if len(g) == 1:
            offsets[g[0]].update(counts)
        else:
            first = root(g[0])
            for v in g[1:]:
                parent[root(v)] = first
    parts = defaultdict(list)
    rows = defaultdict(dict)
    for v in parent:
        parts[root(v)].append(v)
    for g, counts in groups.items():
        if len(g) > 1:
            rows[root(g[0])][g] = counts
    return [(sorted(part), rows[key]) for key, part in parts.items()], offsets


def solve_component(vertices, groups, offsets, cap):
    """Return exact edit cost and order, or (None, [], ...) if infeasible.

    Group keys are sorted tuples, with the reference winner first. Each
    grouped row carries a Counter indexed by channel. The value for a
    residual mask depends only on groups wholly contained in that mask.
    """
    vertices = sorted(vertices)
    b = len(vertices)
    pos = {v: i for i, v in enumerate(vertices)}
    terms = []
    for g, counts in groups.items():
        local = [pos[v] for v in g]
        mask = sum(1 << i for i in local)
        terms.append((mask, local, tuple(counts.items()), sum(counts.values())))
    base = [dict(offsets.get(v, {})) for v in vertices]
    if any(max(counts.values(), default=0) > cap for counts in base):
        return None, [], 0
    impossible = 1 + sum(t[3] for t in terms)
    first = {}

    @lru_cache(None)
    def value(mask):
        if not mask:
            return 0
        load = [offset.copy() for offset in base]
        edits = [0] * b
        for required, members, counts, total in terms:
            if required & mask != required:
                continue
            for i in members:
                for c, weight in counts:
                    load[i][c] = load[i].get(c, 0) + weight
                if i != members[0]:
                    edits[i] += total
        best = impossible
        remaining = mask
        while remaining:
            bit = remaining & -remaining
            remaining ^= bit
            i = bit.bit_length() - 1
            if edits[i] >= best or max(load[i].values(), default=0) > cap:
                continue
            candidate = edits[i] + value(mask ^ bit)
            if candidate < best:
                first[mask], best = i, candidate
                if best == 0:
                    break
        return best

    mask = (1 << b) - 1
    best = value(mask)
    states = value.cache_info().currsize
    order = []
    if best == impossible:
        return None, order, states
    while mask:
        i = first[mask]
        order.append(vertices[i])
        mask ^= 1 << i
    return best, order, states

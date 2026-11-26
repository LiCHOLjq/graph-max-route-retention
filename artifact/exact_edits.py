"""Minimum changed ID winners at a fixed priority-induced peak."""

from collections import Counter, defaultdict
from heapq import heappop, heappush
from itertools import permutations
from math import ceil, isfinite
from time import monotonic
import random

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


def _score(n, groups, order):
    if sorted(order) != list(range(n)):
        raise ValueError("Invalid order")
    rank = {v: i for i, v in enumerate(order)}
    loads = Counter()
    cost = 0
    for g, counts in groups.items():
        v = min(g, key=rank.__getitem__)
        for c, m in counts.items():
            loads[c, v] += m
            cost += m * (v != g[0])
    return max(loads.values(), default=0), cost


def _peel(n, chan, groups, cap):
    degree = [[0] * chan for _ in range(n)]
    damage, saved = [0] * n, [0] * n
    incidence = [[] for _ in range(n)]
    for g, counts in groups.items():
        cells = sum(counts.values())
        for v in g:
            incidence[v].append(g)
            for c, m in counts.items():
                degree[v][c] += m
            if v == g[0]:
                saved[v] += cells
            else:
                damage[v] += cells
    done = set()
    live = set(groups)
    queue = []

    def insert(v):
        if max(degree[v], default=0) <= cap:
            heappush(queue, (damage[v], -saved[v], v))

    for v in range(n):
        insert(v)
    order = []
    safe = n
    while queue:
        d, s, v = heappop(queue)
        if v in done or (d, s) != (damage[v], -saved[v]):
            continue
        if d and safe == n:
            safe = len(order)
        done.add(v)
        order.append(v)
        affected = set()
        for g in incidence[v]:
            if g not in live:
                continue
            live.remove(g)
            counts = groups[g]
            cells = sum(counts.values())
            for w in g:
                if w in done:
                    continue
                affected.add(w)
                for c, m in counts.items():
                    degree[w][c] -= m
                if w == g[0]:
                    saved[w] -= cells
                else:
                    damage[w] -= cells
        for w in affected:
            insert(w)
    return order, min(safe, len(order))


def _topology(core, selected, limit=256):
    # Each directed arc has a witness winner variable. One directed cycle
    # yields a valid cut forbidding simultaneous selection of its witnesses.
    out = {v: {} for v in core}
    for g, v, column in selected:
        for w in g:
            if w != v:
                out[v][w] = column
    state, parent = {}, {}
    finished, cuts = [], set()
    for root in core:
        if state.get(root):
            continue
        state[root] = 1
        stack = [(root, iter(out[root].items()))]
        while stack:
            v, it = stack[-1]
            arc = next(it, None)
            if arc is None:
                state[v] = 2
                finished.append(v)
                stack.pop()
                continue
            w, column = arc
            if state.get(w, 0) == 0:
                parent[w] = (v, column)
                state[w] = 1
                stack.append((w, iter(out[w].items())))
            elif state[w] == 1:
                cycle = [column]
                u = v
                while u != w:
                    u, j = parent[u]
                    cycle.append(j)
                cuts.add(tuple(sorted(set(cycle))))
                if len(cuts) >= limit:
                    return None, cuts
    return (None, cuts) if cuts else (finished[::-1], set())


def exact_edits(n, edges, K, seconds=15):
    """Return a verified feasible order, bounds and status for the edit objective.

    A zero-damage feasible source may be moved to the front of any optimum.
    Owners of rows containing it then become canonical, and all other winner
    loads weakly decrease. Fix such a prefix, then solve a binary winner
    assignment on the residual tie groups with lazy directed-cycle cuts.
    """
    start = monotonic()
    groups = defaultdict(Counter)
    for c, channel in enumerate(edges):
        for g in channel:
            groups[tuple(sorted(g))][c] += 1
    order, safe = _peel(n, len(edges), groups, K)
    prefix = order[:safe]
    core = order[safe:]
    base = dict(order=None, upper=None, lower=0, core_n=len(core), safe_n=safe,
                core_groups=0, variables=0, cuts=0, rounds=0)
    if len(order) < n:
        base.update(status="infeasible_peak", core_n=n-safe, elapsed_s=monotonic()-start)
        return base

    achieved, upper = _score(n, groups, order)
    if achieved > K:
        raise ArithmeticError("Invalid greedy incumbent")
    best = order
    active = set(core)
    remaining = {g: m for g, m in groups.items() if active.issuperset(g)}
    canonical, forced = Counter(), Counter()
    free = []
    for g, counts in remaining.items():
        for c, count in counts.items():
            canonical[c, g[0]] += count
            if len(g) == 1:
                forced[c, g[0]] += count
        if len(g) != 1:
            free.append((g, counts))
    lower = sum(max(0, load - K) for load in canonical.values())
    base["core_groups"] = len(remaining)

    def finish(status):
        if lower > upper:
            raise ArithmeticError("Integer bounds inconsistent")
        base.update(status="optimal" if lower == upper else status, upper=int(upper),
                    lower=int(lower), order=best, elapsed_s=monotonic()-start)
        return base

    if lower == upper:
        return finish("optimal")

    rows, cols, values = [], [], []
    cost, offsets = [], []
    addr = {}
    for i, (g, counts) in enumerate(free):
        offsets.append(len(cost))
        for v in g:
            j = len(cost)
            cost.append(sum(counts.values()) if v != g[0] else 0)
            rows.append(i)
            cols.append(j)
            values.append(1)
            for c, m in counts.items():
                r = addr.setdefault((c, v), len(free) + len(addr))
                rows.append(r)
                cols.append(j)
                values.append(m)
    lb = [1] * len(free) + [-np.inf] * len(addr)
    ub = [1] * len(free) + [K - forced[a] for a in addr]
    base["variables"] = len(cost)
    known = set()
    while monotonic() - start < seconds:
        matrix = coo_matrix((values, (rows, cols)), shape=(len(ub), len(cost))).tocsr()
        left = seconds - (monotonic() - start)
        if left <= 0:
            break
        result = milp(cost, integrality=np.ones(len(cost)), bounds=Bounds(0, 1),
                      constraints=LinearConstraint(matrix, lb, ub),
                      options={"time_limit": left, "mip_rel_gap": 0.0})
        base["rounds"] += 1
        dual = getattr(result, "mip_dual_bound", None)
        if dual is not None and isfinite(dual):
            lower = max(lower, ceil(dual - 1e-5))
        if lower == upper:
            return finish("optimal")
        if result.x is None:
            return finish("time_limit" if result.status == 1 else "solver_interrupted")
        selected = []
        for (g, _), offset in zip(free, offsets):
            part = result.x[offset:offset+len(g)]
            k = int(np.argmax(part))
            if part[k] < 1 - 1e-5 or abs(sum(part) - 1) > 1e-5:
                return finish("no_integral_incumbent")
            selected.append((g, g[k], offset + k))
        suffix, cycles = _topology(core, selected)
        if suffix is not None:
            candidate = prefix + suffix
            achieved, changes = _score(n, groups, candidate)
            if achieved > K:
                raise ArithmeticError("Invalid MILP order")
            if changes < upper:
                upper, best = changes, candidate
            return finish("time_limit" if result.status == 1 else "solver_interrupted")
        new = cycles - known
        if not new:
            return finish("stalled")
        for cycle in new:
            rows.extend([len(ub)] * len(cycle))
            cols.extend(cycle)
            values.extend([1] * len(cycle))
            lb.append(-np.inf)
            ub.append(len(cycle) - 1)
        known.update(new)
        base["cuts"] = len(known)
    return finish("time_limit")


def _check():
    rng = random.Random(200711)
    count = cycles = 0
    for i in range(105):
        n = 2 + i % 5
        edges = [[tuple(sorted(rng.sample(range(n), rng.randint(1, n))))
                  for _ in range(3 + i % 8)] for _ in range(1+i % 3)]
        groups = defaultdict(Counter)
        for c, ch in enumerate(edges):
            for g in ch:
                groups[g][c] += 1
        possible = [_score(n, groups, order) for order in permutations(range(n))]
        K = min(v for v, _ in possible) + (i % 3) - 1
        solution = exact_edits(n, edges, K)
        feasible = [change for v, change in possible if v <= K]
        if feasible:
            assert solution["status"] == "optimal", solution
            assert solution["lower"] == solution["upper"] == min(feasible)
            assert _score(n, groups, solution["order"])[1] == min(feasible)
        else:
            assert solution["status"] == "infeasible_peak"
        count += 1
        cycles += solution["cuts"]
    print(f"{count} exhaustive checks passed, {cycles} cycle cuts generated")


if __name__ == "__main__":
    _check()

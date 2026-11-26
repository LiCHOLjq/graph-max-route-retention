"""Post hoc bounds on changed ID winners under a fixed peak capacity."""

import itertools
import math
import random
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def _bound(n, channels, peak, integral):
    if peak < 0 or int(peak) != peak:
        raise ValueError("Peak must be a nonnegative integer")
    groups = defaultdict(Counter)
    forced = Counter()
    canonical_peak = 0
    for c, channel in enumerate(channels):
        canonical = Counter()
        for row in channel:
            group = tuple(sorted(row))
            if not group or group[0] < 0 or group[-1] >= n:
                raise ValueError("Invalid tie set")
            canonical[group[0]] += 1
            if len(group) == 1:
                forced[c, group[0]] += 1
            else:
                groups[group][c] += 1
        canonical_peak = max(canonical_peak, max(canonical.values(), default=0))
    if canonical_peak <= peak:
        return 0
    if max(forced.values(), default=0) > peak:
        raise ValueError("Infeasible peak: compulsory singleton load")

    # A simplex chooses a distribution on the winners of each group. Reusing
    # its probabilities in all channel capacities couples matching tie sets.
    group_ids, columns, objective = [], [], []
    cap_rows, cap_cols, multiplicities = [], [], []
    cap_idx = {}
    starts, totals = [], []
    for i, (group, counts) in enumerate(groups.items()):
        starts.append(len(columns))
        total = sum(counts.values())
        totals.append(total)
        for v in group:
            j = len(columns)
            columns.append(j)
            group_ids.append(i)
            objective.append(0 if v == group[0] else total)
            for c, m in counts.items():
                row = cap_idx.setdefault((c, v), len(cap_idx))
                cap_rows.append(row)
                cap_cols.append(j)
                multiplicities.append(m)
    ng, nv = len(groups), len(columns)
    equality = coo_matrix((np.ones(nv), (group_ids, columns)), shape=(ng, nv)).tocsr()
    capacity = coo_matrix((multiplicities, (cap_rows, cap_cols)),
                          shape=(len(cap_idx), nv)).tocsr()
    rhs = np.array([peak - forced[address] for address in cap_idx], dtype=np.int64)
    result = linprog(objective, A_eq=equality, b_eq=np.ones(ng), A_ub=capacity,
                     b_ub=rhs, bounds=(0, None), method="highs-ds")
    if not result.success:
        if result.status == 2:
            raise ValueError("Infeasible peak for this relaxation")
        raise RuntimeError(f"LP failed: {result.message}")

    # Any nonnegative channel/address prices give a valid lower bound:
    # sum_g min_v (cost_gv + A_gv^T price) - rhs^T price. Round prices
    # to dyadic rationals, recompute exactly, and take no primal LP value on faith.
    scale = 1 << 30
    prices = [max(0, round(-float(v) * scale)) for v in result.ineqlin.marginals]
    priced = [c * scale for c in objective]
    for r, j, m in zip(cap_rows, cap_cols, multiplicities):
        priced[j] += prices[r] * m
    stops = starts[1:] + [nv]
    dual = sum(min(priced[a:b]) for a, b in zip(starts, stops))
    dual -= sum(int(u) * p for u, p in zip(rhs, prices))
    dual = max(0, dual)
    if integral:
        # For a single channel the unscaled mass variables are a transportation
        # flow. Validate its integer primal solution and close the dual gap.
        load = Counter()
        changes = 0
        for (group, _), m, a, b in zip(groups.items(), totals, starts, stops):
            flow = [round(m * p) for p in result.x[a:b]]
            if sum(flow) != m or min(flow) < 0:
                raise ArithmeticError("Nonintegral primal flow")
            for v, x in zip(group, flow):
                load[v] += x
            changes += m - flow[0]
        if any(x + forced[0, v] > peak for v, x in load.items()):
            raise ArithmeticError("Invalid primal capacity")
        if (dual + scale - 1) // scale != changes:
            raise ArithmeticError("Unclosed integer min-cost flow gap")
        return changes

    # Downward rounding if the dyadic numerator exceeds double precision.
    bound = dual / scale
    num, den = bound.as_integer_ratio()
    if num * scale > dual * den:
        bound = math.nextafter(bound, -math.inf)
    return bound


def independent_change_lb(n, edges, K):
    """Exact minimum changes if each row/channel can freely choose its winner."""
    return sum(_bound(n, [channel], K, integral=True) for channel in edges)


def common_change_lb(n, edges, K):
    """Certified fractional LP lower bound with one simplex per distinct tie set.

    A shared priority has one common, integral winner per group. This
    relaxation permits fractions and ignores order consistency across groups.
    The returned value is in changed row/channel cells.
    """
    return float(_bound(n, edges, K, integral=False))


def _small_checks():
    from verify import independent_peak

    rng = random.Random(41409)
    checked = strict = 0
    for step in range(90):
        n = 2 + step % 3
        channels = [[tuple(sorted(rng.sample(range(n), rng.randint(1, n))))
                     for _ in range(2 + step % 3)] for _ in range(1 + step % 3)]
        capacity = independent_peak(n, channels) + (step % 2)
        direct = 0
        for channel in channels:
            direct += min(sum(a != g[0] for a, g in zip(winners, channel))
                          for winners in itertools.product(*channel)
                          if max(Counter(winners).values(), default=0) <= capacity)
        assert direct == independent_change_lb(n, channels, capacity)
        feasible = []
        for order in itertools.permutations(range(n)):
            rank = {v: i for i, v in enumerate(order)}
            winners = [[min(g, key=rank.__getitem__) for g in channel] for channel in channels]
            if all(max(Counter(w).values(), default=0) <= capacity for w in winners):
                feasible.append(sum(a != g[0] for channel, w in zip(channels, winners)
                                    for a, g in zip(w, channel)))
        try:
            common = common_change_lb(n, channels, capacity)
        except ValueError:
            assert not feasible
        else:
            assert direct <= common + 1e-5
            assert not feasible or common <= min(feasible) + 1e-7
            strict += common > direct + 1e-5
        checked += 1
    print(f"{checked} cases checked; {strict} strictly stronger common-group bounds")


if __name__ == "__main__":
    _small_checks()

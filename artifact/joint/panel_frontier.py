"""Exact execution-slot minima for four fixed routing priorities on the frozen panels."""

import argparse
import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


@lru_cache(maxsize=None)
def subset_space(n):
    subsets = np.arange(1 << n, dtype=np.int32)
    # The bit at position S identifies a prefix subset. One fast reachability
    # step for vertex j maps S to S + 2**j when j is not yet present.
    absent_masks = []
    for j in range(n):
        absent = (subsets & (1 << j)) == 0
        absent_masks.append(int.from_bytes(np.packbits(absent, bitorder="little").tobytes(), "little"))
    return subsets, absent_masks


def subset_width(masks):
    n = len(masks)
    subsets, _ = subset_space(n)
    widths = np.zeros(subsets.shape, dtype=np.uint8)
    pending = ((1 << n) - 1) ^ subsets
    for u, deps in enumerate(masks):
        widths += ((subsets & (1 << u)) != 0) & ((pending & deps) != 0)
    return widths


def solve_execution(masks):
    """Budget decision on every prefix subset, with exact reconstruction and lower audit."""
    n = len(masks)
    states, absent = subset_space(n)
    full = (1 << n) - 1
    widths = subset_width(masks)
    nbytes = (len(states) + 7) // 8

    def feasibility(budget):
        if budget < 0:
            return False, 0
        allowed = int.from_bytes(np.packbits(widths <= budget, bitorder="little").tobytes(), "little")
        reachable = 1
        wave = 1
        for _ in range(n):
            successors = 0
            for v, missing in enumerate(absent):
                successors |= (wave & missing) << (1 << v)
            wave = successors & allowed
            reachable |= wave
            if not wave:
                break
        return bool(reachable >> full), reachable

    low, high = -1, n - 1
    while high - low > 1:
        mid = (low + high) // 2
        if feasibility(mid)[0]:
            high = mid
        else:
            low = mid
    ok, reachable = feasibility(high)
    low_ok, lower_reachable = feasibility(high - 1)
    assert ok and not low_ok
    lookup = reachable.to_bytes(nbytes, "little")
    state = full
    reversed_order = []
    while state:
        for v in range(n):
            cut = state ^ (1 << v)
            if state & (1 << v) and lookup[cut >> 3] & (1 << (cut % 8)):
                reversed_order.append(v)
                state = cut
                break
        else:
            raise AssertionError("No reachable predecessor")
    order = list(reversed(reversed_order))
    # Last-read simulation independent of subset-width computation.
    live_until = [max((j for j, v in enumerate(order) if (1 << v) & masks[u]), default=-1)
                  for u in order]
    occupancy = [0] + [sum(start <= i < last for start, last in enumerate(live_until))
                       for i in range(n)]
    assert max(occupancy) == high
    return {"slots": high, "execution": order, "after_cut": occupancy,
            "one_below_reachable_prefix_count": lower_reachable.bit_count(),
            "one_below_reachable_bitmap_sha256": hashlib.sha256(
                lower_reachable.to_bytes(nbytes, "little")).hexdigest()}


def panel_case(panel):
    closed = [set(vs) for vs in panel["closed"]]
    n = len(closed)
    assert n == 18
    orders = {k: panel["orders"][k] for k in ["id", "minimax", "degree"]}
    orders["reverse_id"] = list(reversed(orders["id"]))
    x = np.array(panel["X"])
    ties = [[sorted(v for v in row if x[v, c] == max(x[w, c] for w in row))
             for c in range(x.shape[1])] for row in closed]
    results = {}
    cached = {}
    for name, order in [("tagged", None)] + list(orders.items()):
        rank = None if order is None else {v: i for i, v in enumerate(order)}
        masks = []
        for u, donors in enumerate(closed):
            can_forward = rank is None or all(rank[u] >= rank[w] for w in donors)
            masks.append(sum(1 << v for v in donors - {u} if not can_forward or not donors <= closed[v]))
        key = tuple(masks)
        if key not in cached:
            cached[key] = solve_execution(key)
        opt = dict(cached[key])
        if rank is not None:
            counts = Counter()
            edits = 0
            for cells in ties:
                for c, group in enumerate(cells):
                    winner = min(group, key=rank.__getitem__)
                    counts[winner, c] += 1
                    edits += winner != min(group)
            opt.update(priority=order, write_peak=max(counts.values()), edits=edits)
        results[name] = opt

    assert results["tagged"]["slots"] == panel["optimal_slots"]
    direct = list(results[o] for o in orders)
    route_opt = min((p["write_peak"], p["edits"]) for p in direct)
    assert route_opt[0] == panel["optimal_peak"] == results["minimax"]["write_peak"]
    best = min(p["slots"] for p in direct)
    at_peak = min(p["slots"] for p in direct if p["write_peak"] == route_opt[0])
    at_route = min(p["slots"] for p in direct if (p["write_peak"], p["edits"]) == route_opt)
    points = set((p["slots"], p["write_peak"], p["edits"]) for p in direct)
    front = sorted(t for t in points if not any(
        q != t and all(a <= b for a, b in zip(q, t)) for q in points))
    return {"graph": panel["graph"], "root": panel["root"], "original_ids": panel["original_ids"],
            "direct": {k:results[k] for k in orders}, "tagged": results["tagged"],
            "candidate_frontier": front, "minimum_direct_slots": best,
            "minimum_slots_at_best_peak": at_peak, "minimum_slots_at_best_peak_and_edits": at_route,
            "minimum_peak_and_candidate_edits": route_opt}


def summary(cases):
    result = Counter()
    for case in cases:
        a = case["minimum_direct_slots"]
        b = case["minimum_slots_at_best_peak"]
        c = case["minimum_slots_at_best_peak_and_edits"]
        tagged = case["tagged"]["slots"]
        for k, d in {"gap_for_peak": b - a, "gap_for_retention_at_peak": c - b,
                     "gap_for_route": c - a, "direct_tag_gap_at_route": c - tagged}.items():
            assert d >= 0
            result[k + "_positive"] += int(d > 0)
            result[k + "_sum"] += d
        result["panels"] += 1
        result["min_tagged_slot_sum"] += tagged
        result["min_direct_candidate_slot_sum"] += a
        result["min_direct_slot_sum_at_best_route"] += c
        result["multi_point_candidate_frontiers"] += len(case["candidate_frontier"]) > 1
    return dict(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    path = HERE / "inputs" / "panels.json"
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    manifest = json.loads((HERE / "inputs" / "manifest.json").read_text(encoding="utf8"))
    assert digest == manifest["panels"]["sha256"]
    cases = [panel_case(p) for p in json.loads(source)]
    assert len(cases) == 64
    data = {"scope": "Exact execution spectrum minimum conditional on each of four priorities. "
                     "Only peak has a global routing certificate. Edits optimal among tested priorities at that peak.",
            "frontier_tuple": ["slots", "write peak", "edits vs ID"],
            "cover": "Prefix subsets, cut budget feasibility and last-use replay; "
                     "one-below bitmap uses little-endian bit at position S for reachable written-prefix subset S",
            "input_sha256": digest, "all": summary(cases), "by_source": {
                name: summary([case for case in cases if case["graph"] == name])
                for name in sorted({case["graph"] for case in cases})}, "cases": cases}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf8")
    print(json.dumps({k:data[k] for k in ("all", "by_source")}, sort_keys=True))


if __name__ == "__main__":
    main()

"""All-priority/all-execution direct-row frontiers for archived 18-vertex panels."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import time
import numpy as np

from panel_frontier import solve_execution, subset_width, subset_space


HERE = Path(__file__).resolve().parent
SELECTION = {("CA-GrQc", 6291), ("Facebook", 3812)}


def bits(mask):
    return [v for v in range(mask.bit_length()) if mask & (1 << v)]


def zeta(a):
    stride = 1
    while stride < len(a):
        rows = a.reshape(-1, 2 * stride)
        rows[:, stride:] += rows[:, :stride]
        stride *= 2


class RouteDP:
    """Profile every remaining-set's next winner, bottleneck writes and route edits."""

    def __init__(self, closed, features):
        self.n = n = len(closed)
        self.full = (1 << n) - 1
        self.dep = [sum(1 << w for w in row - {u}) for u, row in enumerate(closed)]
        channels = len(features[0])
        if n * channels >= 125:
            raise ValueError("The uint8 route DP supports fewer than 125 receiver-channel cells")
        cells = []
        for row in closed:
            for c in range(channels):
                y = max(features[u][c] for u in row)
                ties = [u for u in row if features[u][c] == y]
                cells.append((c, ties))
        self.cells = cells
        self.peak = np.zeros((n, 1 << n), dtype=np.uint8)
        self.cost = np.zeros_like(self.peak)
        for u in range(n):
            for c in range(channels):
                counts = np.zeros(1 << n, dtype=np.uint8)
                for channel, ties in cells:
                    if c == channel and u in ties:
                        mask = sum(1 << v for v in ties)
                        counts[mask] += 1
                        if u != min(ties):
                            self.cost[u, mask] += 1
                zeta(counts)
                np.maximum(self.peak[u], counts, out=self.peak[u])
            zeta(self.cost[u])
        states = np.arange(1 << n, dtype=np.int32)
        card = np.fromiter((s.bit_count() for s in range(len(states))), dtype=np.uint8)
        self.layers = []
        for k in range(1, n + 1):
            layer = states[card == k]
            self.layers.append([(u, layer[(layer & (1 << u)) != 0]) for u in range(n)])

    def evaluate(self, order):
        rank = {v:i for i,v in enumerate(order)}
        writes = Counter()
        edits = 0
        for c, ties in self.cells:
            winner = min(ties, key=rank.__getitem__)
            writes[winner, c] += 1
            edits += winner != min(ties)
        return max(writes.values()), edits

    def possible(self, last, cap):
        """Monotone peeling and precedence: each eligible action can move to the front."""
        remaining = self.full
        while remaining:
            for u in bits(remaining):
                if last & (1 << u) and remaining & self.dep[u]:
                    continue
                if self.peak[u, remaining] <= cap:
                    remaining ^= 1 << u
                    break
            else:
                return False
        return True

    @lru_cache(maxsize=None)
    def optimize(self, last, cap):
        if not self.possible(last, cap):
            return None
        if last:
            best = self.optimize(0, cap)
            if best is not None:
                _, _, order = best
                suffix = self.full
                for u in order:
                    if last & (1 << u) and self.dep[u] & suffix:
                        break
                    suffix ^= 1 << u
                else:
                    return best
        # In state R exactly its vertices remain unordered. Selecting u claims
        # cells containing u whose whole tie set lies in R. The remaining cost
        # depends only on R without u, not on the already dispatched sequence.
        inf = 127
        dp = np.full(1 << self.n, inf, dtype=np.uint8)
        dp[0] = 0
        for layer in self.layers:
            for u, target in layer:
                if last & (1 << u):
                    target = target[(target & self.dep[u]) == 0]
                target = target[self.peak[u, target] <= cap]
                prev = dp[target ^ (1 << u)]
                dp[target] = np.minimum(dp[target], prev + self.cost[u,target])
        assert dp[-1] < inf
        remaining = self.full
        priority = []
        while remaining:
            for u in bits(remaining):
                if last & (1 << u) and self.dep[u] & remaining:
                    continue
                nxt = remaining ^ (1 << u)
                if (self.peak[u,remaining] <= cap
                        and dp[remaining] == int(dp[nxt]) + int(self.cost[u, remaining])):
                    priority.append(u)
                    remaining = nxt
                    break
            else:
                raise AssertionError("Could not reconstruct the optimal route")
        peak, edits = self.evaluate(priority)
        assert edits == int(dp[-1]) and peak <= cap
        return edits, peak, priority


def solve_panel(panel, seconds, *, allowed_directions=None):
    """Solve the induced panel, optionally restricting which inclusions allow forwarding.

    The optional donor-indexed bit masks restrict reads only. Features, priority
    comparisons, synchronous winners and reference edits stay on the panel.
    """
    deadline = time.monotonic() + seconds

    def check_limit():
        if time.monotonic() > deadline:
            raise TimeoutError("Per-panel computation budget exceeded")

    closed = [set(vs) for vs in panel["closed"]]
    n = len(closed)
    if not 2 <= n <= 18:
        raise ValueError("The panel solver supports 2 through 18 vertices")
    full = (1 << n) - 1
    route = RouteDP(closed, panel["X"])
    baseline_masks = route.dep
    forwardable = [sum(1 << v for v in row - {u} if row <= closed[v]) for u,row in enumerate(closed)]
    if allowed_directions is not None:
        if len(allowed_directions) != n or any(
                mask < 0 or mask & ~local for mask, local in zip(allowed_directions, forwardable)):
            raise ValueError("Allowed directions must be a subset of induced-panel inclusions")
        forwardable = list(allowed_directions)
    eligible = [u for u in range(n) if forwardable[u]]
    # Specifying a subset requires every vertex in it to follow all its neighbors.
    # An independent subset always admits some order witnessing this requirement.
    subsets = [0]
    for u in eligible:
        subsets += [s | (1 << u) for s in subsets if not(s & baseline_masks[u])]
    if len(subsets) > 16384:
        raise ValueError("The panel solver supports at most 16384 eligible independent sets")
    maximal = [s for s in subsets if all(s & ((1 << u) | baseline_masks[u]) for u in eligible)]

    def unsafe(s):
        return tuple(m & ~forwardable[u] if s & (1 << u) else m for u,m in enumerate(baseline_masks))

    widths = subset_width(baseline_masks)
    states, missing = subset_space(n)
    savings = {}
    for u in eligible:
        # One donor slot disappears from the cut exactly when all future unsafe
        # readers were made safe and there was at least one such future reader.
        b = baseline_masks[u]
        suffix = full ^ states
        savings[u] = ((states & (1 << u)) != 0) & ((suffix & b) != 0) & (
            (suffix & (b & ~forwardable[u])) == 0)

    @lru_cache(maxsize=None)
    def feasible(s, capacity):
        check_limit()
        cut = widths.copy()
        for u in bits(s):
            cut -= savings[u]
        allowed = int.from_bytes(np.packbits(cut <= capacity, bitorder="little").tobytes(),"little")
        wave = 1
        for _ in range(n):
            nxt = 0
            for u, m in enumerate(missing):
                nxt |= (wave & m) << (1 << u)
            wave = nxt & allowed
            if not wave:
                return False
        return bool(wave >> full)

    base = solve_execution(tuple(baseline_masks))["slots"]
    tag = solve_execution(tuple(m & ~s for m,s in zip(baseline_masks, forwardable)))["slots"]
    if allowed_directions is None:
        assert tag == panel["optimal_slots"]
    @lru_cache(maxsize=None)
    def witness(s):
        return solve_execution(unsafe(s))

    budget_records = []
    attainable = {}
    reqsets = {}
    for b in range(tag, base + 1):
        maxpass = [s for s in maximal if feasible(s, b)]
        minima = []
        candidates = sorted((s for s in subsets if any(s & t == s for t in maxpass)),
                            key=lambda v:(v.bit_count(),v))
        for s in candidates:
            check_limit()
            if not any((s & t) == t for t in minima) and feasible(s,b):
                minima.append(s)
        reqsets[b] = [bits(s) for s in minima]
        if not minima:
            budget_records.append({"slots_budget":b,"no_execution":True})
            continue
        for k in range(panel["optimal_peak"],max(map(len,closed))+1):
            best = None
            for last in minima:
                check_limit()
                r = route.optimize(last,k)
                if r is not None and (best is None or r[:2] < best[0][:2]):
                    best = r,last
            if best is None:
                budget_records.append({"slots_budget":b, "write_cap":k, "feasible":False})
                continue
            (edits, peak, priority),last = best
            rank = {v:i for i,v in enumerate(priority)}
            realized = sum(1 << u for u in eligible if all(rank[u] >= rank[w] for w in closed[u]))
            assert last & realized == last
            cert = witness(realized)
            assert cert["slots"] <= b
            point = (cert["slots"],peak,edits)
            attainable[point] = {"triple": point, "priority":priority, "required_last":bits(last),
                                 "eligible_realized_last":bits(realized), "execution_certificate":cert}
            budget_records.append({"slots_budget":b,"write_cap":k,"min_edits":edits,"witness":point})
            if edits == 0:
                break
    frontier = sorted(p for p in attainable if not any(
        q != p and all(x <= y for x,y in zip(q,p)) for q in attainable))
    pk, tagged_e = panel["optimal_peak"], route.optimize(0,panel["optimal_peak"])[0]
    route.optimize.cache_clear()
    return {"graph":panel["graph"],"root":panel["root"],"original_ids":panel["original_ids"],
            "eligible":eligible,"independent_sets":len(subsets),"maximal_independent_sets":len(maximal),
            "minimal_sets_by_slot_budget":reqsets, "budget_table":budget_records,
            "tagged_lex_opt":[tag,pk,tagged_e], "direct_frontier":[attainable[p] for p in frontier],
            "direct_min_slots":min(p[0] for p in frontier),
            "direct_slots_at_best_peak_edits":min(p[0] for p in frontier if p[1:] == (pk,tagged_e)),
            "feasibility_tests":feasible.cache_info().currsize}


def guarded_case(job):
    panel, seconds = job
    try:
        return solve_panel(panel, seconds)
    except TimeoutError:
        RouteDP.optimize.cache_clear()
        return {"graph": panel["graph"], "root": panel["root"], "unresolved": "time budget",
                "budget_seconds": seconds}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--all-flagged", type=Path, metavar="PANEL_FRONTIER_JSON",
                    help="Post hoc all panels with positive four-priority minimum-slots/optimal-route gap")
    ap.add_argument("--all-panels", action="store_true", help="Analyze all 64 panels without screening")
    ap.add_argument("--workers", type=int, choices=range(1,7),default=1,
                    help="At most six independent panel processes")
    ap.add_argument("--seconds", type=int, default=180, help="Wall-time budget per panel, checked between searches")
    args = ap.parse_args()
    data = (HERE/"inputs/panels.json").read_bytes()
    digest = sha256(data).hexdigest()
    assert json.loads((HERE/"inputs/manifest.json").read_text(encoding="utf8"))["panels"]["sha256"] == digest
    selection = SELECTION
    scope = "Two post hoc four-priority frontier examples"
    all_inputs = json.loads(data)
    if args.seconds < 1:
        ap.error("--seconds must be positive")
    if args.all_panels:
        if args.all_flagged:
            ap.error("--all-panels and --all-flagged are mutually exclusive")
        selection = {(p["graph"], p["root"]) for p in all_inputs}
        assert len(selection) == 64
        scope = "All 64 archived 18-vertex panels, without filtering on candidate outcomes"
    if args.all_flagged is not None:
        before = json.loads(args.all_flagged.read_text(encoding="utf8"))
        assert before["input_sha256"] == digest
        selection = {(p["graph"],p["root"]) for p in before["cases"]
                     if p["minimum_slots_at_best_peak_and_edits"] > p["minimum_direct_slots"]}
        assert len(selection) == 10
        scope = "All ten positive four-priority gaps, identified after the restricted priority screen"
    jobs = [(p,args.seconds) for p in all_inputs if (p["graph"],p["root"]) in selection]
    panels = []
    if args.workers == 1:
        stream = map(guarded_case, jobs)
        pool = None
    else:
        pool = ProcessPoolExecutor(max_workers=args.workers)
        stream = pool.map(guarded_case, jobs)
    try:
        for result in stream:
            panels.append(result)
            print(result["graph"], result["root"], result.get("unresolved", "certified"),flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    assert len(panels) == len(selection)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps({"selection":scope,
        "scope":"Exact all-priority all-execution Pareto triples, universal named-original reads, given features",
        "tuple":["slots","write_peak","edits"],"panels_sha256":digest,
        "certified_count":sum("unresolved" not in p for p in panels),
        "unresolved_count":sum("unresolved" in p for p in panels),"cases":panels},
        separators=(",",":"))+"\n", encoding="utf8")


if __name__ == "__main__":
    main()

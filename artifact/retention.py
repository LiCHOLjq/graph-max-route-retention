"""Preserve canonical (minimum source ID) winners under a feasible peak cap.

Only the peak constraint and the lexicographic-order claim are exact. The
damage-aware builders and subsequent relocations approximate minimum changes.
"""
from collections import defaultdict
from fractions import Fraction
from heapq import heapify, heappop, heappush


class _Snapshot:
    def __init__(self, n, edges, cap):
        self.n, self.cap, self.channels = n, cap, len(edges)
        self.incident = [[] for _ in range(n)]
        self.group, self.channel, self.canonical = [], [], []
        self.count = [[0] * self.channels for _ in range(n)]
        self.original_load = [[0] * self.channels for _ in range(n)]
        for c, column in enumerate(edges):
            for tie in column:
                row = len(self.group)
                group = tuple(map(int, tie))
                canonical = min(group)
                self.group.append(group)
                self.channel.append(c)
                self.canonical.append(canonical)
                self.original_load[canonical][c] += 1
                for v in group:
                    self.incident[v].append(row)
                    self.count[v][c] += 1

    def replay(self, order):
        rank = [0] * self.n
        for i, v in enumerate(order):
            rank[v] = i
        winners = [min(g, key=rank.__getitem__) for g in self.group]
        loads = [[0] * self.channels for _ in range(self.n)]
        changes = 0
        for r, w in enumerate(winners):
            loads[w][self.channel[r]] += 1
            changes += w != self.canonical[r]
        if max((max(x, default=0) for x in loads), default=0) > self.cap:
            raise AssertionError("Returned order exceeds the supplied cap")
        return rank, winners, loads, changes

    def build(self, method):
        counts = [row.copy() for row in self.count]
        retired = bytearray(len(self.group))
        used = bytearray(self.n)
        revision = [0] * self.n
        harms = [0] * self.n
        gains = [0] * self.n
        relief = [0] * self.n
        # Credit opportunities that displace a canonical winner whose original
        # address was overloaded. This is a static heuristic, not a lower bound.
        overloaded = [self.original_load[w][c] > self.cap
                      for w, c in zip(self.canonical, self.channel)]
        for v, incident in enumerate(self.incident):
            harms[v] = sum(v != self.canonical[r] for r in incident)
            gains[v] = len(incident) - harms[v]
            relief[v] = sum(overloaded[r] and v != self.canonical[r] for r in incident)

        def key(v):
            if method == "lex":
                return (v,)
            if method == "damage":
                return harms[v], -gains[v], v
            # Zero-damage choices precede positive-damage choices. A larger
            # relief/changes fraction then favors harm at overloaded addresses.
            return bool(harms[v]), -Fraction(relief[v], max(1, harms[v])), harms[v], -gains[v], v

        available = [(key(v), v, 0) for v, row in enumerate(counts)
                     if max(row, default=0) <= self.cap]
        heapify(available)
        order = []
        while available:
            _, v, stamp = heappop(available)
            if used[v] or stamp != revision[v]:
                continue
            order.append(v)
            used[v] = 1
            affected = set()
            for r in self.incident[v]:
                if retired[r]:
                    continue
                retired[r] = 1
                c, wanted = self.channel[r], self.canonical[r]
                for u in self.group[r]:
                    if u != v:
                        counts[u][c] -= 1
                        if u == wanted:
                            gains[u] -= 1
                        else:
                            harms[u] -= 1
                            relief[u] -= overloaded[r]
                        affected.add(u)
            for u in affected:
                revision[u] += 1
                if max(counts[u], default=0) <= self.cap:
                    heappush(available, (key(u), u, revision[u]))
        if len(order) != self.n:
            raise ValueError("Infeasible peak cap")
        return order

    def polish(self, initial, passes=4):
        order = initial.copy()
        rank, winners, loads, _ = self.replay(order)
        for _ in range(passes):
            improved = False
            for leftward in (True, False):
                vertices = range(self.n) if leftward else reversed(range(self.n))
                for v in vertices:
                    # Only crossing a current winner (left) or the best
                    # remaining alternative (right) changes any row's winner.
                    events = defaultdict(list)
                    for r in self.incident[v]:
                        old = winners[r]
                        if leftward and old != v:
                            events[rank[old]].append((r, v))
                        elif not leftward and old == v and len(self.group[r]) > 1:
                            alt = min((u for u in self.group[r] if u != v), key=rank.__getitem__)
                            events[rank[alt]].append((r, alt))
                    additions = defaultdict(int)
                    delta = best_delta = 0
                    target = None
                    points = sorted(events, reverse=leftward)
                    for where in points:
                        feasible = True
                        for r, new in events[where]:
                            c, wanted = self.channel[r], self.canonical[r]
                            additions[new, c] += 1
                            if loads[new][c] + additions[new, c] > self.cap:
                                feasible = False
                                break
                            delta += int(new != wanted) - int(winners[r] != wanted)
                        if not feasible:
                            break
                        if delta < best_delta:
                            target, best_delta = where, delta
                    if target is None:
                        continue
                    for where in points:
                        for r, new in events[where]:
                            c = self.channel[r]
                            loads[winners[r]][c] -= 1
                            loads[new][c] += 1
                            winners[r] = new
                        if where == target:
                            break
                    old_position = rank[v]
                    order.pop(old_position)
                    order.insert(target, v)
                    lo, hi = sorted((old_position, target))
                    for i in range(lo, hi + 1):
                        rank[order[i]] = i
                    improved = True
            if not improved:
                break
        _, verified, _, _ = self.replay(order)
        if winners != verified:
            raise AssertionError("Relocation and replay disagree")
        return order


def retain(n, edges, K):
    """Return named, independently peak-checked global orders for a snapshot."""
    snapshot = _Snapshot(n, edges, K)
    orders = {name: snapshot.build(name) for name in ("lex", "damage", "relief")}
    best = min(orders.values(), key=lambda p: snapshot.replay(p)[3])
    orders["relocate"] = snapshot.polish(best)
    return orders

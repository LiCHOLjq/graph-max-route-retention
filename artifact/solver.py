"""Exact shared-priority minimax routing for colored tie sets."""
from heapq import heapify, heappop, heappush


def optimize(n, edges, precedence=()):
    """Return the order, its peak, a residual witness set and its lower bound."""
    channels = len(edges)
    counts = [[0] * channels for _ in range(n)]
    incidence = [[] for _ in range(n)]
    rows = []
    for channel, tie_sets in enumerate(edges):
        for group in tie_sets:
            row = len(rows)
            rows.append((channel, group))
            for source in group:
                incidence[source].append(row)
                counts[source][channel] += 1
    outgoing = [[] for _ in range(n)]
    indegree = [0] * n
    for a, b in set(precedence):
        outgoing[a].append(b)
        indegree[b] += 1
    costs = [max(row, default=0) for row in counts]
    heap = [(cost, v) for v, cost in enumerate(costs) if indegree[v] == 0]
    heapify(heap)
    retired = bytearray(len(rows))
    chosen = bytearray(n)
    order = []
    peak = witness_at = 0
    while heap:
        cost, v = heappop(heap)
        if chosen[v] or cost != costs[v]:
            continue
        if cost > peak:
            peak, witness_at = cost, len(order)
        order.append(v)
        chosen[v] = 1
        affected = set()
        for row in incidence[v]:
            if retired[row]:
                continue
            retired[row] = 1
            channel, group = rows[row]
            for u in group:
                counts[u][channel] -= 1
                if u != v:
                    affected.add(u)
        for u in affected:
            new_cost = max(counts[u])
            if new_cost < costs[u]:
                costs[u] = new_cost
                if indegree[u] == 0:
                    heappush(heap, (new_cost, u))
        for u in outgoing[v]:
            indegree[u] -= 1
            if indegree[u] == 0:
                heappush(heap, (costs[u], u))
    if len(order) != n:
        raise ValueError("The priority constraints contain a directed cycle")
    return order, peak, order[witness_at:], peak

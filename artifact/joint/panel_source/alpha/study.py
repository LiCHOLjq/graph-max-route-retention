"""Static original-row backups for an in-place closed-neighborhood join."""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from heapq import heapify, heappop, heappush
from itertools import combinations
from pathlib import Path
import gzip
import json

ROOT = Path(__file__).resolve().parent


def indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask -= bit


def load(path):
    adj = defaultdict(set)
    with gzip.open(path, "rt") as f:
        matrix = ".mtx" in path.name
        dimensions = matrix
        for line in f:
            if line.startswith(("%", "#")) or not line.strip():
                continue
            fields = line.split()
            if dimensions:
                n, m = map(int, fields[:2])
                assert n == m
                adj.update((i, set()) for i in range(1, n+1))
                dimensions = False
                continue
            u, v = map(int, fields[:2])
            adj[u]; adj[v]
            if u != v and (not matrix or float(fields[2]) != 0):
                adj[u].add(v)
                adj[v].add(u)
    return adj


def hash_key(*items):
    return sha256("|".join(map(str, items)).encode("utf8")).digest()


def panels(adj, name, count=16, size=18):
    seen = set()
    for root in sorted(adj, key=lambda v: hash_key(name, v)):
        chosen = {root}
        boundary = set(adj[root])
        while boundary and len(chosen) < size:
            v = min(boundary, key=lambda u: hash_key(name, root, u))
            chosen.add(v)
            boundary.update(adj[v])
            boundary -= chosen
        ids = tuple(sorted(chosen))
        if len(ids) == size and ids not in seen:
            yield root, ids
            seen.add(ids)
            if len(seen) == count:
                return
    raise ValueError("Insufficient distinct connected panels")


def rows(graph, ids):
    index = {u:i for i,u in enumerate(ids)}
    return [sum(1 << index[v] for v in graph[u] if v in index) for u in ids]


def conflicts(adj):
    closed = [a | 1 << i for i,a in enumerate(adj)]
    return [sum(1 << j for j in indices(a) if closed[i] & ~closed[j] and closed[j] & ~closed[i])
            for i,a in enumerate(adj)]


def minimum_cover(adj):
    @lru_cache(None)
    def solve(active):
        u = max(indices(active), key=lambda i: (adj[i]&active).bit_count(), default=None)
        if u is None or not adj[u] & active:
            return 0
        nbr = adj[u] & active
        with_u = 1 << u | solve(active & ~(1 << u))
        without_u = nbr | solve(active & ~nbr & ~(1 << u))
        return min((with_u, without_u), key=lambda m:(m.bit_count(),m))
    return solve((1 << len(adj))-1)


def deletion(adj):
    closed = [a | 1 << i for i,a in enumerate(adj)]
    @lru_cache(None)
    def solve(active):
        for i in indices(active):
            for j in indices(adj[i] & active):
                if i >= j:
                    continue
                a, b = closed[i] & active & ~closed[j], closed[j] & active & ~closed[i]
                if a and b:
                    # These four surviving vertices induce a path or a cycle.
                    obstacle = (1 << i) | (1 << j) | (a & -a) | (b & -b)
                    choices = [(1 << k) | solve(active ^ (1 << k)) for k in indices(obstacle)]
                    return min(choices, key=lambda m:(m.bit_count(),m))
        return 0
    return solve((1 << len(adj))-1)


def greedy_cover(adj):
    alive = set(range(len(adj)))
    degree = [a.bit_count() for a in adj]
    queue = [(d,i) for i,d in enumerate(degree)]
    heapify(queue)
    kept = set()
    while alive:
        d, u = heappop(queue)
        if u not in alive or degree[u] != d:
            continue
        kept.add(u)
        removed = {u} | (set(indices(adj[u])) & alive)
        alive.difference_update(removed)
        for v in sorted(removed):
            for w in indices(adj[v]):
                if w in alive:
                    degree[w] -= 1
                    heappush(queue,(degree[w],w))
    return set(range(len(adj))) - kept


def order_cost(adj, order):
    closed = [a | 1 << i for i,a in enumerate(adj)]
    pos = {u:i for i,u in enumerate(order)}
    return sum(any(pos[u] < pos[v] and closed[u] & ~closed[v] for v in indices(a))
               for u,a in enumerate(adj))


def replay(adj, shadow):
    ids = range(len(adj))
    order = sorted(ids, key=lambda i:(i not in shadow, adj[i].bit_count(),i))
    old = [1 << i for i in ids]
    x = old.copy()
    for u in order:
        out = x[u]
        for v in indices(adj[u]):
            out |= old[v] if v in shadow else x[v]
        x[u] = out
    assert x == [a | 1 << i for i,a in enumerate(adj)]
    return order


def maximal_matching(adj):
    used = set()
    found = []
    for i,a in enumerate(adj):
        if i in used:
            continue
        for j in indices(a):
            if j not in used:
                used.update((i,j))
                found.append([i,j])
                break
    return found


def panel(graph, ids, root):
    adj = rows(graph,ids)
    h = conflicts(adj)
    opt, opaque, relax = minimum_cover(h), minimum_cover(adj), deletion(adj)
    ids0 = list(range(len(adj)))
    orders = [ids0,ids0[::-1],sorted(ids0,key=lambda i:(adj[i].bit_count(),i)),
              sorted(ids0,key=lambda i:(-adj[i].bit_count(),i))]
    policy = set(indices(opt))
    return dict(root=root, ids=ids, edges=sum(a.bit_count() for a in adj)//2,
                shadow=sorted(policy), opaque=list(indices(opaque)), delete=list(indices(relax)),
                greedy=len(greedy_cover(h)), fixed=[order_cost(adj,o) for o in orders],
                order=replay(adj,policy))


def main():
    output={}
    for path in sorted((ROOT/'inputs').glob('*.gz')):
        graph=load(path)
        ids=sorted(graph)
        adj=rows(graph,ids)
        h=conflicts(adj)
        cover=greedy_cover(h)
        matching=maximal_matching(h)
        order=replay(adj,cover)
        result=[panel(graph, sub, root) for root,sub in panels(graph,path.name)]
        output[path.name]=dict(sha256=sha256(path.read_bytes()).hexdigest(),
            whole=dict(vertices=len(ids),edges=sum(x.bit_count() for x in adj)//2,
                       conflicts=sum(x.bit_count() for x in h)//2,
                       matching=[[ids[i],ids[j]] for i,j in matching],
                       shadow=[ids[i] for i in sorted(cover)],order=[ids[i] for i in order]),
            panels=result)
        print(path.name, len(matching),len(cover), [(len(x['delete']),len(x['shadow']),len(x['opaque'])) for x in result],flush=True)
    with gzip.open(ROOT/'results.json.gz','wt',encoding='utf8') as f:
        json.dump(output,f,separators=(',',':'))


if __name__ == '__main__':
    main()

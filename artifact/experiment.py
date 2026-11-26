"""Run the graph operator study and write replayable witnesses and measurements."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve

from data import load_graph, load_labels
from solver import optimize
from verify import independent_peak


def features(x, y):
    rng = np.random.default_rng(20261124)
    train = np.sort(np.concatenate([
        rng.permutation(np.flatnonzero(y == k))[:max(1, (y == k).sum() // 2)]
        for k in np.unique(y)
    ]))
    attrs = np.flatnonzero(np.ptp(x, axis=0) > 0)
    sample = np.sort(rng.choice(attrs, min(16, len(attrs)), replace=False))
    a = x.astype(float)
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-30)
    design = a[train]
    gram = design @ design.T
    gram.flat[::len(train)+1] += 1
    coef = solve(gram, np.eye(y.max()+1)[y[train]], assume_a='pos')
    scores = a @ (design.T @ coef)
    def bins(q):
        cuts = np.quantile(scores[train], q, axis=0)
        return (scores[:, None, :] > cuts[None, :, :]).sum(axis=1)
    return dict(bit1=bins([.5]), bit2=bins([.25,.5,.75]), full=scores,
                raw16=x[:,sample], unique=rng.standard_normal(scores.shape)), train, sample


def tie_sets(adj, x):
    rows = [u for u, nb in enumerate(adj) if len(nb)]
    edges = [[] for _ in range(x.shape[1])]
    maxima = []
    for u in rows:
        nb = np.asarray(adj[u], dtype=int)
        values = x[nb]
        best = values.max(axis=0)
        maxima.append(best)
        for c, col in enumerate(edges):
            col.append(tuple(map(int, nb[values[:, c] == best[c]])))
    return edges, np.array(rows), np.asarray(maxima)


def route(n, edges, order):
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(n)
    return np.array([[min(group, key=rank.__getitem__) for group in col]
                     for col in edges], dtype=np.int32).T.copy()


def peak(w, n):
    return int(max(np.bincount(col, minlength=n).max() for col in w.T))


def lower_bound(n, edges, subset, arcs):
    subset = set(subset)
    roots = subset - {v for u, v in arcs if u in subset and v in subset}
    counts = np.zeros((n,len(edges)), dtype=int)
    for c, col in enumerate(edges):
        for group in col:
            if subset.issuperset(group):
                counts[list(group), c] += 1
    return int(counts[list(roots)].max(axis=1).min())


def run(name, out):
    start = perf_counter()
    adj, raw = load_graph(name)
    n = len(adj)
    xs, train, sample = features(raw, load_labels(name))
    features_seconds = perf_counter() - start
    degrees = np.array([len(nb) for nb in adj])
    base = {'id':np.arange(n), 'degree':np.argsort(degrees,kind='stable'),
            'degree_desc':np.argsort(-degrees,kind='stable')}
    results = []
    for mode, x in xs.items():
        t = perf_counter()
        edges, rows, maxima = tie_sets(adj,x)
        tie_seconds = perf_counter()-t
        cnt = np.zeros((n,len(edges)), dtype=int)
        for c,col in enumerate(edges):
            for group in col:
                cnt[list(group),c] += 1
        t = perf_counter()
        order, opt, witness, _ = optimize(n,edges)
        solve_seconds = perf_counter()-t
        assert lower_bound(n,edges,witness,[]) == opt
        orders = {**base,'static':np.argsort(cnt.max(axis=1),kind='stable'),'opt':order}
        routes = {k:route(n,edges,v) for k,v in orders.items()}
        loads = {k:peak(a,n) for k,a in routes.items()}
        assert all(np.array_equal(x[w,np.arange(x.shape[1])],maxima) for w in routes.values())
        assert loads['opt'] == opt
        rng = np.random.default_rng(1701)
        random = [peak(route(n,edges,rng.permutation(n)),n) for _ in range(20)]
        separate = max(optimize(n,[col])[1] for col in edges)
        free = independent_peak(n,edges)
        assert free <= separate <= opt <= min(random+list(loads.values()))
        sizes = np.array([[len(g) for g in col] for col in edges]).T
        result = dict(graph=name,mode=mode,n=n,rows=len(rows),channels=x.shape[1],
                      ties=int((sizes>1).sum()),positive_ties=int(((sizes>1)&(maxima>0)).sum()),
                      cells=sizes.size,incidences=int(sizes.sum()),peaks=loads,random=random,
                      per_channel=separate, independent=free,witness_size=len(witness),
                      winner_changes=int((routes['id']!=routes['opt']).sum()),
                      fit_and_features_s=features_seconds,tie_sets_s=tie_seconds,solve_s=solve_seconds)
        np.savez_compressed(out/f'order_{name}_{mode}.npz',order=order,certificate=witness,
                            train=train,sampled_raw_columns=sample,destinations=rows)
        if mode in ('bit1','bit2','full'):
            np.savez_compressed(out/f'routes_{name}_{mode}.npz',n=n,
                                **{key:routes[key] for key in ('id','degree','opt')})
        if mode=='bit1':
            pos = [[g for g, m in zip(col,maxima[:,c]) if m>0] for c,col in enumerate(edges)]
            pos_id = max(max(np.bincount([min(g) for g in col],minlength=n)) for col in pos)
            result['positive_only'] = dict(id=int(pos_id),opt=optimize(n,pos)[1])
            freeze = []
            shuffled = rng.permutation(len(rows))
            for fraction in (0.05,0.25,1.0):
                fixed = shuffled[:int(len(rows)*fraction)]
                arcs = set()
                for col in edges:
                    for j in fixed:
                        g = col[j]
                        v = min(g)
                        arcs.update((v,u) for u in g if u!=v)
                t = perf_counter()
                p, best, s, _ = optimize(n,edges,arcs)
                seconds = perf_counter()-t
                w = route(n,edges,p)
                assert peak(w,n)==best==lower_bound(n,edges,s,arcs)
                assert np.array_equal(w[fixed], routes['id'][fixed])
                freeze.append(dict(fraction=fraction,rows=len(fixed),arcs=len(arcs),peak=best,
                                   changed=int((w!=routes['id']).sum()),solve_s=seconds))
            result['freeze'] = freeze
        results.append(result)
        print(name,mode,loads,'independent',free,'per-channel',separate,flush=True)
    (out/f'{name}.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('graphs',nargs='*',default=['cora','citeseer','cornell'])
    args=parser.parse_args()
    dest=Path('results')
    dest.mkdir(exist_ok=True)
    for graph in args.graphs:
        run(graph,dest)

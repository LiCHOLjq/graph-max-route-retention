"""Validate component factorization and compare all archived real edit-cap cases."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np
from component_dp import decompose, grouped, solve_component
from exact_edits import _peel
from experiment import peak, route
from retention_study import instances


def summarize(parts):
    return dict(sorted(Counter(len(v) for v, _ in parts).items()))


def oracle():
    rng = random.Random(455053)
    tested = no_solution = 0
    for trial in range(48):
        n = 2 + trial % 5
        channels = 1 + trial % 3
        edges = [[tuple(rng.sample(range(n), rng.randint(1, min(n, 3))))
                  for _ in range(1 + trial % 7)] for _ in range(channels)]
        groups = grouped(edges)
        parts, offsets = decompose(groups)
        cells = [(c, tuple(sorted(g))) for c,col in enumerate(edges) for g in col]
        opt = {}
        for order in permutations(range(n)):
            ranks = {v:i for i,v in enumerate(order)}
            addresses = Counter()
            edits = 0
            for c, group in cells:
                w = min(group, key=ranks.__getitem__)
                addresses[c, w] += 1
                edits += w != group[0]
            k = max(addresses.values())
            opt[k] = min(opt.get(k, len(cells)+1), edits)
        for cap in range(1, 2+trial%7):
            feasible = [v for k,v in opt.items() if k <= cap]
            truth = min(feasible, default=None)
            runs = [solve_component(v, g, offsets, cap) for v,g in parts]
            incompatible = any(max(o.values()) > cap for o in offsets.values())
            actual = None if incompatible or any(r[0] is None for r in runs) else sum(r[0] for r in runs)
            assert actual == truth
            if actual is None:
                no_solution += 1
            else:
                order = [v for _,part,_ in runs for v in part]
                order += sorted(set(range(n)) - set(order))
                w = route(n,edges,order)
                assert peak(w,n)<=cap and int((w!=route(n,edges,list(range(n)))).sum())==truth
            tested += 1
    # Each independent star has three tied pairs, peak 1, and optimum 2 edits.
    copies = 128
    edges = [[(4*i,4*i+j) for i in range(copies) for j in (1,2,3)]]
    parts, offsets = decompose(grouped(edges))
    runs = [solve_component(v,g,offsets,1) for v,g in parts]
    order = [v for _,part,_ in runs for v in part]
    w = route(copies*4, edges, order)
    edits = int((w!=route(copies*4, edges, list(range(copies*4)))).sum())
    assert peak(w,copies*4)==1 and edits==sum(r[0] for r in runs)==2*copies
    return dict(permutation_cases=tested,infeasible_cases=no_solution,
                synthetic_copies=copies,synthetic_vertices=copies*4,
                synthetic_edits=edits,synthetic_states=sum(r[2] for r in runs))


def case(n, edges, cap, incumbent, limit):
    start = perf_counter()
    groups = grouped(edges)
    size_before = summarize(decompose(groups)[0])
    greedy, safe = _peel(n,len(edges),groups,cap)
    assert len(greedy)==n
    prefix = greedy[:safe]
    active = set(greedy[safe:])
    residual = {g:cs for g,cs in groups.items() if active.issuperset(g)}
    parts, offsets = decompose(residual)
    assert all(max(cs.values())<=cap for cs in offsets.values())
    rank = {int(v):i for i,v in enumerate(incumbent)}
    order = prefix.copy()
    covered = set()
    solved_sizes = []
    solved_edits = oversized_edits = states = oversized_lb = 0
    for vertices, component in parts:
        covered.update(vertices)
        if len(vertices)<=limit:
            edits, partial, count = solve_component(vertices, component, offsets, cap)
            assert edits is not None
            solved_sizes.append(len(vertices))
            solved_edits += edits
            states += count
        else:
            partial = sorted(vertices,key=rank.__getitem__)
            loads = Counter()
            for g, counts in component.items():
                w = min(g, key=rank.__getitem__)
                if w != g[0]:
                    oversized_edits += sum(counts.values())
                for c,m in counts.items():
                    loads[g[0],c] += m
            oversized_lb += sum(max(0,m+offsets.get(v,{}).get(c,0)-cap)
                                for (v,c),m in loads.items())
        order.extend(partial)
    order.extend(sorted(active-covered))
    assert sorted(order)==list(range(n))
    w = route(n,edges,order)
    original = route(n,edges,list(range(n)))
    edits = int((w!=original).sum())
    assert peak(w,n)<=cap and edits==solved_edits+oversized_edits
    lower = solved_edits+oversized_lb
    assert lower<=edits<=int((route(n,edges,incumbent)!=original).sum())
    return dict(raw_component_size_histogram=size_before,
                residual_component_size_histogram=summarize(parts),
                zero_damage_prefix=safe, residual_uncontested=len(active-covered),
                dp_solved_component_sizes=solved_sizes,dp_exact_component_edits=solved_edits,
                dp_states=states,component_lower=lower,replayed_upper=edits,
                replayed_peak=peak(w,n),closed_by_this_check=lower==edits,
                elapsed_s=perf_counter()-start), np.asarray(order,dtype=np.int32)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--limit',type=int,default=17)
    p.add_argument('--results',type=Path,default=Path('results'))
    args=p.parse_args()
    oracle_result=oracle()
    rows, orders = [], {}
    for graph in ('cora','citeseer','cornell','texas'):
        cases=json.loads((args.results/f'retention_{graph}.json').read_text())
        for mode,adj,edges in instances(graph):
            for item in (r for r in cases if r['mode']==mode):
                cap=item['cap']
                name=f'{graph}_{mode}_{cap}'
                with np.load(args.results/f'best_{name}.npz') as f: incumbent=f['order']
                result,orders[name]=case(len(adj),edges,cap,incumbent,args.limit)
                rows.append(dict(graph=graph,mode=mode,cap=cap,**result))
                print(name,result['residual_component_size_histogram'],
                      result['component_lower'],result['replayed_upper'],flush=True)
    assert len(rows)==16
    provenance={file:sha256(Path(file).read_bytes()).hexdigest()
                for file in ['component_dp.py','component_study.py']}
    archive=args.results/'component_dp_orders.npz'
    np.savez_compressed(archive,**orders)
    payload=dict(limit=args.limit,python=sys.version,affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
                 source_sha256=provenance,orders_sha256=sha256(archive.read_bytes()).hexdigest(),
                 oracle=oracle_result,cases=rows)
    (args.results/'component_dp.json').write_text(json.dumps(payload,indent=2)+'\n')


if __name__=='__main__':
    main()

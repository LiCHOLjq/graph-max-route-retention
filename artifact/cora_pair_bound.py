"""Strengthen the winner MILP at the most common reused source comparisons.

For a source pair a,b, introduce a continuous order indicator y_ab. Each
chosen winner a of a group containing b forces y_ab=1 (and b forces 0).
If the pair itself occurs as a group, its binary winner supplies y_ab.
Every shared priority satisfies these constraints. Separation of longer
cycles uses the same topological witness checker as the original solver.
"""
import argparse
from collections import Counter, defaultdict
import json
from math import ceil, isfinite
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from cora_extended import replay
from exact_edits import _peel, _topology
from retention_study import instances


def solve(n, edges, cap, incumbent, starting_lower, seconds):
    start = perf_counter()
    peak, upper = replay(n, edges, incumbent)
    assert peak <= cap
    groups = defaultdict(Counter)
    for c, col in enumerate(edges):
        for group in col:
            groups[tuple(sorted(group))][c] += 1
    peel, safe = _peel(n, len(edges), groups, cap)
    assert len(peel) == n
    core = peel[safe:]
    active = set(core)
    fixed, loads = Counter(), Counter()
    free = []
    for g, m in groups.items():
        if active.issuperset(g):
            for c, count in m.items():
                loads[g[0], c] += count
                if len(g) == 1:
                    fixed[g[0], c] += count
            if len(g) > 1:
                free.append((g,m))
    hot = {v for (v,c), load in loads.items() if load > cap}
    addresses, links = defaultdict(list), defaultdict(list)
    row, column, coeff, lower, maximum = [], [], [], [], []
    objective, integral, offsets = [], [], []

    def constraint(terms, lo, hi):
        r = len(lower)
        for j, w in terms:
            row.append(r); column.append(j); coeff.append(w)
        lower.append(lo); maximum.append(hi)

    pairs = {}
    for g, m in free:
        if len(g) == 2:
            pairs[g] = None
    for g, m in free:
        base = len(objective)
        offsets.append(base)
        for i, v in enumerate(g):
            objective.append(0 if i == 0 else sum(m.values()))
            integral.append(1)
            for c,count in m.items():
                addresses[v,c].append((base+i,count))
            for k in range(i):
                u = g[k]
                if (u,v) in pairs or u in hot or v in hot:
                    links[u,v].append((base+k,base+i))
        if len(g)==2:
            pairs[g]=base
        constraint(((base+i,1) for i in range(len(g))),1,1)
    for addr,terms in addresses.items():
        constraint(terms,-np.inf,cap-fixed[addr])
    constraint(((j,c) for j,c in enumerate(objective) if c),-np.inf,upper)
    pair_count=0; pair_rows=0
    for pair, refs in links.items():
        if len(refs)<2:
            continue
        y = pairs.get(pair)
        if y is None:
            y=len(objective); objective.append(0); integral.append(0)
        for wins_first,wins_second in refs:
            if y!=wins_first:
                constraint(((wins_first,1),(y,-1)),-np.inf,0)
                constraint(((wins_second,1),(y,1)),-np.inf,1)
                pair_rows+=2
        pair_count+=1
    cuts=set(); rounds=0; lb=starting_lower; best=np.asarray(incumbent)
    while lb<upper and perf_counter()-start<seconds:
        mat=coo_matrix((coeff,(row,column)),shape=(len(lower),len(objective))).tocsr()
        left=seconds-(perf_counter()-start)
        if left<=0:break
        sol=milp(objective, integrality=integral,bounds=Bounds(0,1),
                 constraints=LinearConstraint(mat,lower,maximum),
                 options={"time_limit":left,"mip_rel_gap":0.0})
        rounds+=1
        dual=getattr(sol,"mip_dual_bound",None)
        if dual is not None and isfinite(dual):lb=max(lb,ceil(dual-1e-5))
        assert lb<=upper
        if lb==upper or sol.x is None:break
        selected=[]
        for (g,m), base in zip(free,offsets):
            choice=sol.x[base:base+len(g)]
            i=int(np.argmax(choice))
            if choice[i]<1-1e-5 or abs(sum(choice)-1)>1e-5:
                break
            selected.append((g,g[i],base+i))
        if len(selected)!=len(free):break
        suffix,cycles=_topology(core, selected)
        if suffix is not None:
            order=np.asarray(peel[:safe]+suffix)
            peak,cost=replay(n,edges,order)
            assert peak<=cap and cost>=lb
            if cost<upper:upper,best=cost,order
            break
        add=cycles-cuts
        if not add:break
        for cycle in add:constraint(((j,1) for j in cycle),-np.inf,len(cycle)-1)
        cuts.update(add)
    return best, dict(lower=lb, upper=upper, hot_sources=len(hot), tracked_pairs=pair_count,
                      pair_inequalities=pair_rows, rounds=rounds, cycle_cuts=len(cuts),
                      variables=len(objective), seconds=perf_counter()-start)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cap",type=int)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seconds",type=float,default=120)
    args=p.parse_args()
    stem=f"bit1_{args.cap}"
    report=args.out/f"pairs_{stem}.json"
    if report.exists():raise FileExistsError(report)
    prior=json.loads((args.out/f"{stem}.json").read_text())
    with np.load(args.out/f"repair_order_{stem}.npz",allow_pickle=False) as saved:
        order=saved["order"]
    _,adj,edges=next(it for it in instances("cora") if it[0]=="bit1")
    best, row=solve(len(adj),edges,args.cap,order,prior["interval"][0],args.seconds)
    peak,changed=replay(len(adj),edges,best)
    assert peak<=args.cap and changed==row["upper"]
    row.update(graph="cora",mode="bit1",cap=args.cap,budget_seconds=args.seconds,
               achieved_peak=peak,affinity=sorted(os.sched_getaffinity(0)))
    np.savez_compressed(args.out/f"pair_order_{stem}.npz",order=best.astype(np.int32))
    report.write_text(json.dumps(row,indent=2)+"\n")
    print(stem,row,flush=True)


if __name__=="__main__":
    main()

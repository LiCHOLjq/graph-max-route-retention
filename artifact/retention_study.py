"""Post hoc stability comparison. Run from this directory."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from data import load_graph, load_labels
from experiment import features, peak, route, tie_sets
from retention import retain
from retention_bound import common_change_lb, independent_change_lb
from solver import optimize


def instances(name):
    if name == "texas":
        from holdout_data import load_texas
        adj, raw, labels = load_texas()
    else:
        adj, raw = load_graph(name)
        labels = load_labels(name)
    xs, _, _ = features(raw,labels)
    for mode in ('bit1','bit2','raw16'):
        edges, _, _ = tie_sets(adj,xs[mode])
        yield mode, adj, edges


def study(name, out):
    records=[]
    for mode, adj, edges in instances(name):
        n=len(adj)
        id_w=route(n,edges,list(range(n)))
        id_peak=peak(id_w,n)
        p, k, _, _=optimize(n,edges)
        caps=[k]
        if mode=='bit1' and id_peak>k+1:
            caps.append((id_peak+k)//2)
        degree=np.argsort([len(g) for g in adj],kind='stable')
        for cap in caps:
            start=perf_counter()
            orders=retain(n,edges,cap)
            wall=perf_counter()-start
            orders.update(degree=degree,minimax=p)
            changes={}
            peaks={}
            for key, order in orders.items():
                w=route(n,edges,order)
                peaks[key]=peak(w,n)
                changes[key]=int((w!=id_w).sum())
            assert all(peaks[key]<=cap for key in ('lex','damage','relief','relocate','minimax'))
            best=min((v,key) for key,v in changes.items() if peaks[key]<=cap)
            counts=np.array([np.bincount(col,minlength=n) for col in id_w.T])
            excess=int(np.maximum(counts-cap,0).sum())
            t=perf_counter()
            free=independent_change_lb(n,edges,cap)
            common=common_change_lb(n,edges,cap)
            lb=max(free, math.ceil(common))
            assert excess<=free<=lb<=best[0]
            row=dict(name=name,mode=mode,k_star=k,cap=cap,id_peak=id_peak,
                     cells=id_w.size,edits=changes,peaks=peaks,overload_lb=excess,
                     independent_lb=free,common_lp=common,lower=lb,
                     feasible_edits=best[0],feasible_method=best[1],
                     heuristic_s=wall,bounds_s=perf_counter()-t)
            print(name,mode,cap,changes,'bounds',lb,best[0],flush=True)
            records.append(row)
            np.savez_compressed(out/f'retention_order_{name}_{mode}_{cap}.npz',
                                **{key:np.array(v,dtype=np.int32) for key,v in orders.items()})
    (out/f'retention_{name}.json').write_text(json.dumps(records,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('graphs',nargs='+')
    args=parser.parse_args()
    for graph in args.graphs:
        study(graph,Path('results'))

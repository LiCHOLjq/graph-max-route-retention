"""Bound the minimum edits with a time-limited integer program and replay."""
import argparse
import json
from pathlib import Path

import numpy as np

from exact_edits import exact_edits
from experiment import peak, route
from retention_study import instances


def run(graph, seconds):
    out=Path('results')
    explored=json.loads((out/f'retention_{graph}.json').read_text())
    records=[]
    for mode,adj,edges in instances(graph):
        n=len(adj)
        id_w=route(n,edges,list(range(n)))
        for exp in (item for item in explored if item['mode']==mode):
            cap=exp['cap']
            with np.load(out/f'retention_order_{graph}_{mode}_{cap}.npz') as priors:
                incumbent=priors[exp['feasible_method']]
            result=exact_edits(n,edges,cap,seconds=seconds)
            candidate=result.pop('order')
            if result['upper'] < exp['feasible_edits']:
                incumbent=candidate
            w=route(n,edges,incumbent)
            ub=int((id_w!=w).sum())
            lb=max(result['lower'],exp['lower'])
            assert peak(w,n)<=cap and lb<=ub==min(result['upper'],exp['feasible_edits'])
            np.savez_compressed(out/f'best_{graph}_{mode}_{cap}.npz',order=incumbent)
            result.update(graph=graph,mode=mode,cap=cap,combined_lower=lb,combined_upper=ub,
                          combined_closed=(lb==ub),budget_s=seconds)
            print(graph,mode,cap,lb,ub,result['status'],flush=True)
            records.append(result)
    (out/f'exact_{graph}.json').write_text(json.dumps(records,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('graph')
    p.add_argument('--seconds',type=float,default=15)
    args=p.parse_args()
    run(args.graph,args.seconds)

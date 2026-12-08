"""Post-primary integer certificates for cases closed by the holdout MILP."""
from pathlib import Path
from collections import Counter
import gzip,json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from check import graph,adjacency

HERE=Path(__file__).resolve().parent


def packing(edges,n):
    if not edges:
        return []
    a,b=zip(*edges)
    matrix=coo_matrix((np.ones(2*len(edges)),(a+b,b+a)),shape=(n,n)).tocsr()
    assignment=maximum_bipartite_matching(matrix,perm_type='column')
    return [(i,int(j)) for i,j in enumerate(assignment) if j>=0]


def clique_partition(neighbors,vertices):
    remaining=set(vertices)
    groups=[]
    while remaining:
        choices=remaining.copy()
        clique=[]
        while choices:
            v=max(choices,key=lambda u:(len(neighbors[u]&choices),len(neighbors[u]&remaining),-u))
            clique.append(v)
            choices &= neighbors[v]
        remaining.difference_update(clique)
        if len(clique)>1:
            groups.append(clique)
    return groups


def refute(neighbors, vertices, budget, calls):
    """Emit a proof that the residual graph has no cover within budget."""
    calls[0]+=1
    if calls[0]>200000:
        raise RuntimeError('proof node bound reached')
    active=set(vertices)
    force=[]
    while True:
        if budget<0:
            return {'forced':force,'negative':True}
        live={v:neighbors[v]&active for v in active}
        active={v for v in active if live[v]}
        if not active:
            raise AssertionError('candidate is not optimal')
        found=None
        for a in sorted(active,key=lambda v:(len(live[v]),v)):
            for b in sorted(live[a]):
                if (live[a]-{b})<=live[b]:
                    found=(a,b)
                    break
            if found:
                break
        if not found:
            break
        a,b=found
        force.append([a,b])
        active.remove(b)
        budget-=1
    groups=clique_partition(neighbors,active)
    if sum(len(g)-1 for g in groups)>budget:
        return {'forced':force,'cliques':groups}
    pivot=max(active,key=lambda v:(len(live[v]),-v))
    return {'forced':force,'pivot':pivot,
            'take':refute(neighbors,active-{pivot},budget-1,calls),
            'omit':refute(neighbors,active-{pivot}-live[pivot],budget-len(live[pivot]),calls)}


def main():
    out={}
    rows=json.load(gzip.open(HERE/'results.json.gz'))['graphs']
    for name,x in rows.items():
        if x['dual_bound']!=len(x['retained']):
            continue
        ids,edges=graph(HERE/'inputs'/name)
        closed=[a|{v} for v,a in enumerate(adjacency(len(ids),edges))]
        conflicts=[(a,b) for a,b in edges if not (closed[a]<=closed[b] or closed[b]<=closed[a])]
        double=packing(conflicts,len(ids))
        size=len(x['retained'])
        item={'upper':size,'cover':x['retained'],'double_matching':double}
        if (len(double)+1)//2<size:
            calls=[0]
            item['refutation']=refute(adjacency(len(ids),conflicts),range(len(ids)),size-1,calls)
            item['branch_nodes']=calls[0]
        out[name]=item
        print(name,size,len(double),item.get('branch_nodes',0),flush=True)
    with gzip.open(HERE/'integer_certificates.json.gz','wt',encoding='utf8') as f:
        json.dump(out,f,separators=(',',':'))


if __name__=='__main__':
    main()

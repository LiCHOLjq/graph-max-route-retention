"""Whole-graph memory contracts for one in-place closed-neighborhood OR sweep."""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import gzip, json, math, os, tarfile

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee

HERE = Path(__file__).resolve().parent


def graph(path):
    if path.name.endswith('.tar.gz'):
        stem = path.name.removesuffix('.tar.gz')
        with tarfile.open(path) as pack:
            lines = pack.extractfile(f'{stem}/{stem}.mtx').read().splitlines()
    else:
        lines = gzip.decompress(path.read_bytes()).splitlines()
    matrix = lines[0].startswith(b'%%MatrixMarket')
    lines = (line.split() for line in lines if line and not line.startswith((b'#', b'%')))
    if matrix:
        next(lines)
    pairs = set()
    for row in lines:
        u, v = map(int, row[:2])
        if u != v and (not matrix or len(row) == 2 or float(row[2]) != 0):
            pairs.add(tuple(sorted((u, v))))
    ids = sorted({v for e in pairs for v in e})
    index = {v:i for i,v in enumerate(ids)}
    edges = sorted((index[a],index[b]) for a,b in pairs)
    return ids,edges


def adjacency(n,edges):
    adj = [set() for _ in range(n)]
    for a,b in edges:
        adj[a].add(b)
        adj[b].add(a)
    return adj


def cover(n, edges):
    adj = adjacency(n,edges)
    # The complement of a greedily grown independent set always covers every edge.
    independent = set()
    for u in sorted(range(n), key=lambda v:(len(adj[v]),v)):
        if adj[u].isdisjoint(independent):
            independent.add(u)
    return set(range(n))-independent


def match(n, edges):
    used=set()
    pairs=[]
    for a,b in edges:
        if a not in used and b not in used:
            pairs.append((a,b))
            used.update((a,b))
    if n<=1100:
        g=nx.Graph(edges)
        other=nx.max_weight_matching(g,maxcardinality=True)
        if len(other)>len(pairs):
            pairs=sorted(tuple(sorted(e)) for e in other)
    assert len({v for e in pairs for v in e})==2*len(pairs)
    return pairs


def optimize(n, edges):
    selected=cover(n,edges)
    matching=match(n,edges)
    if len(selected)==len(matching):
        return selected,matching,len(matching),'matching'
    row=np.repeat(np.arange(len(edges)),2)
    col=np.array(edges).ravel()
    matrix=coo_matrix((np.ones(len(row)),(row,col)),shape=(len(edges),n)).tocsc()
    res=milp(np.ones(n),integrality=np.ones(n),bounds=Bounds(0,1),
             constraints=LinearConstraint(matrix,1,np.inf),
             options={'time_limit':20,'mip_rel_gap':0.0})
    if res.x is not None:
        proposal={i for i,x in enumerate(res.x) if x>0.5}
        if len(proposal)<len(selected) and all(a in proposal or b in proposal for a,b in edges):
            selected=proposal
    dual=getattr(res,'mip_dual_bound',None)
    bound=max(len(matching),math.ceil(dual-1e-5) if dual is not None and math.isfinite(dual) else 0)
    assert bound<=len(selected)
    return selected,matching,bound,str(res.message)


def replay(order, closed, hazard):
    n=len(closed)
    position={v:i for i,v in enumerate(order)}
    last={u:max((position[v] for v in hazard[u] if position[v]>position[u]),default=-1) for u in order}
    # Original values are independent symbols. OR on one-hot integers carries
    # the entire input-dependency set in each row, testing every Boolean input.
    data=[1<<i for i in range(n)]
    target=[sum(1<<j for j in neighbors) for neighbors in closed]
    owners={}
    free=[]
    pool=[]
    ends=defaultdict(list)
    delta=[0]*(n+1)
    copies=0
    for u,j in last.items():
        if j>=0:
            ends[j].append(u)
            delta[position[u]]+=1
            delta[j]-=1
            copies+=1
    for i,v in enumerate(order):
        result=0
        for u in closed[v]:
            if u in owners:
                result |= pool[owners[u]]
            else:
                result |= data[u]
        assert result==target[v]
        for u in ends[i]:
            free.append(owners.pop(u))
        if last[v]>i:
            if not free:
                free.append(len(pool))
                pool.append(0)
            slot=free.pop()
            owners[v]=slot
            pool[slot]=data[v]
        data[v]=result
    assert data==target and not owners
    count=peak=0
    for v in delta:
        count+=v
        peak=max(peak,count)
    assert peak==len(pool)
    return {'persistent_for_order':copies,'recycled_peak':peak,
            'order':order,'basis_rows_checked':n}


def run(path):
    ids,edges=graph(path)
    n=len(ids)
    adj=adjacency(n,edges)
    closed=[x|{i} for i,x in enumerate(adj)]
    hazard=[{v for v in adj[u] if not closed[u]<=closed[v]} for u in range(n)]
    conflict=[(a,b) for a,b in edges if b in hazard[a] and a in hazard[b]]
    frozen,pairs,dual,status=optimize(n,conflict)
    generic=cover(n,edges)
    assert all(a in frozen or b in frozen for a,b in conflict)
    assert all(a in generic or b in generic for a,b in edges)
    lower_original=match(n,edges)
    order=sorted(frozen)+sorted(set(range(n))-frozen,key=lambda i:(len(adj[i]),i))
    i,j=zip(*edges)
    rows=i+j
    cols=j+i
    sparse=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(n,n)).tocsr()
    orders={'id':list(range(n)),'rcm':reverse_cuthill_mckee(sparse,symmetric_mode=True).astype(int).tolist(),'cover_first':order}
    observed={k:replay(v,closed,hazard) for k,v in orders.items()}
    assert observed['cover_first']['persistent_for_order']<=len(frozen)
    result=dict(ids=ids,edges=len(edges),conflict_edges=len(conflict),retained=sorted(frozen),matching=pairs,
                dual_bound=dual,solver_status=status,ordinary_cover=sorted(generic),ordinary_matching=lower_original,
                source_sha256=sha256(path.read_bytes()).hexdigest(),orders=observed)
    print(path.name,n,len(conflict),len(pairs),dual,len(frozen),len(lower_original),
          {k:(v['persistent_for_order'],v['recycled_peak']) for k,v in observed.items()},flush=True)
    return result


if __name__=='__main__':
    # P_n has a conflict subpath on its n-2 interior vertices.
    control=[]
    for n in (5,10,30,100):
        adj=adjacency(n,[(i,i+1) for i in range(n-1)])
        closed=[x|{i} for i,x in enumerate(adj)]
        hazard=[{v for v in adj[i] if not closed[i]<=closed[v]} for i in range(n)]
        out=replay(list(range(n)),closed,hazard)
        assert out['recycled_peak']==1
        control.append((n,(n-2)//2,out['recycled_peak']))
    result={'path_controls':control,'cpu':sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
            'graphs':{p.name:run(p) for p in sorted((HERE/'inputs').glob('*.gz'))}}
    with gzip.open(HERE/'results.json.gz','wt',encoding='utf8') as f:
        json.dump(result,f,separators=(',',':'))

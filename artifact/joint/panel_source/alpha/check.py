"""Independent input parsing, exhaustive minimization and symbolic row replay."""
from functools import reduce
from hashlib import sha256
from itertools import combinations,permutations
from operator import or_
from pathlib import Path
import gzip,json

ROOT=Path(__file__).resolve().parent


def read_graph(path):
    with gzip.open(path,'rt') as stream:
        records=[s.split() for s in stream if s.strip() and s[0] not in '#%']
    matrix=path.name.endswith('.mtx.gz')
    if matrix:
        n=int(records.pop(0)[0]); names=set(range(1,n+1))
    else:
        names={int(x) for r in records for x in r[:2]}
    edges={tuple(sorted(map(int,r[:2]))) for r in records
           if r[0]!=r[1] and (not matrix or float(r[2]))}
    g={v:set() for v in names}
    for u,v in edges:g[u].add(v);g[v].add(u)
    return g


def replay(graph, order, backed):
    position={x:i for i,x in enumerate(sorted(graph))}
    assert set(order)==set(graph) and len(order)==len(graph)
    basis={x:1<<i for x,i in position.items()}
    saved={x:basis[x] for x in backed}
    live=basis.copy()
    for u in order:
        live[u]=reduce(or_,(saved.get(v,live[v]) for v in graph[u]),live[u])
    return all(live[u]==reduce(or_,(basis[v] for v in nbr), basis[u]) for u,nbr in graph.items())


def induced_constraints(graph):
    n=len(graph)
    opaque={tuple(sorted((u,v))) for u in graph for v in graph[u]}
    forbidden=set()
    centers=set()
    for group in combinations(range(n),4):
        U=set(group)
        deg={u:len(graph[u]&U) for u in group}
        signature=sorted(deg.values())
        if signature not in ([1,1,2,2],[2,2,2,2]):continue
        forbidden.add(tuple(group))
        centers.update((u,v) for u,v in combinations(group,2) if
                       deg[u]==deg[v]==2 and v in graph[u])
    return opaque,centers,forbidden


def check_minimum(n,witness,constraints):
    bits=[sum(1<<u for u in c) for c in constraints]
    assert all(set(witness)&set(c) for c in constraints)
    if witness:
        # Hitting all obstacles is monotone. Ruling out size k-1 ranks all smaller budgets.
        for chosen in combinations(range(n),len(witness)-1):
            mask=sum(1<<u for u in chosen)
            assert any(not (mask&b) for b in bits)


def exhaustive():
    count=runs=0
    for n in range(2,5):
        pairs=list(combinations(range(n),2))
        for mask in range(1<<len(pairs)):
            g={u:set() for u in range(n)}
            for k,(i,j) in enumerate(pairs):
                if mask>>k&1:g[i].add(j);g[j].add(i)
            for size in range(n+1):
                for old in combinations(range(n),size):
                    closed={v:g[v]|{v} for v in g}
                    for order in permutations(range(n)):
                        expected=all(u in old or v not in g[u] or closed[u]<=closed[v]
                                     for j,v in enumerate(order) for u in order[:j])
                        assert replay(g,order,old)==expected
                        runs+=1
            count+=1
    return dict(graphs=count,shadow_order_pairs=runs)


def audit():
    data=json.load(gzip.open(ROOT/'results.json.gz','rt'))
    report={}
    for fname,entry in data.items():
        src=ROOT/'inputs'/fname
        assert sha256(src.read_bytes()).hexdigest()==entry['sha256']
        g=read_graph(src);w=entry['whole']
        assert len(g)==w['vertices'] and sum(map(len,g.values()))==2*w['edges']
        assert replay(g,w['order'],w['shadow'])
        ends=[v for e in w['matching'] for v in e];assert len(ends)==len(set(ends))
        for u,v in w['matching']:
            assert v in g[u] and (g[u]-g[v]-{v}) and (g[v]-g[u]-{u})
        ids_seen=set()
        for row in entry['panels']:
            ids=tuple(row['ids']);assert len(ids)==18 and ids not in ids_seen; ids_seen.add(ids)
            panel={i:{j for j,x in enumerate(ids) if x in g[u]} for i,u in enumerate(ids)}
            assert replay(panel,row['order'],row['shadow'])
            edges,h,forbidden=induced_constraints(panel)
            for witness,obs in [(row['opaque'],edges),(row['shadow'],h),(row['delete'],forbidden)]:
                check_minimum(len(ids),witness,obs)
            for ranking,cost in zip([list(panel),list(reversed(panel)),
                    sorted(panel,key=lambda i:(len(panel[i]),i)),sorted(panel,key=lambda i:(-len(panel[i]),i))],row['fixed']):
                need={u for j,v in enumerate(ranking) for u in ranking[:j] if u in panel[v]
                      and panel[u]-panel[v]-{v}}
                assert len(need)==cost and replay(panel,ranking,need)
        report[fname]=dict(panels=len(ids_seen),whole_rows=len(g),whole_edges=w['edges'])
    return dict(exhaustive=exhaustive(),sources=report)


if __name__=='__main__':
    print(json.dumps(audit(),indent=2))

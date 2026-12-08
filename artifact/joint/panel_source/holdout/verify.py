"""Read-only scientific check. Standard library; independent of the producer."""
from pathlib import Path
from decimal import Decimal
from hashlib import sha256
from itertools import combinations,accumulate
import gzip,tarfile,json
from io import BytesIO

HERE=Path(__file__).resolve().parent


def closed_rows(path):
    data=gzip.decompress(path.read_bytes())
    if path.name.endswith('.tar.gz'):
        stem=path.name[:-7]
        with tarfile.open(fileobj=BytesIO(data),mode='r:') as pack:
            data=pack.extractfile(stem+'/'+stem+'.mtx').read()
    lines=[l.split() for l in data.splitlines() if l.strip() and l.strip()[:1] not in (b'%',b'#')]
    if '.txt' not in path.name:
        lines=lines[1:]
    graph={}
    for fields in lines:
        a,b=map(int,fields[:2])
        if a==b or ('.txt' not in path.name and len(fields)==3 and Decimal(fields[2].decode())==0):
            continue
        graph.setdefault(a,{a}).add(b)
        graph.setdefault(b,{b}).add(a)
    ids=sorted(graph)
    idx={v:i for i,v in enumerate(ids)}
    return ids,[{idx[v] for v in graph[u]} for u in ids]


def verify_tree(rows,available,k,node):
    available=set(available)
    for a,b in node['forced']:
        assert a in available and b in available and b in rows[a]
        assert ((rows[a]&available)-{b}) <= (rows[b]&available)
        # If b is absent, all its neighbors are selected, including a.
        # Swapping a for b therefore preserves size and feasibility.
        available.remove(b)
        k-=1
    if 'negative' in node:
        assert k<0
    elif 'cliques' in node:
        seen=set()
        bound=0
        for group in node['cliques']:
            s=set(group)
            assert len(s)==len(group) and s<=available and not seen&s
            assert all(b in rows[a] for a,b in combinations(group,2))
            seen|=s
            bound+=len(s)-1
        assert bound>k
    else:
        v=node['pivot']
        assert v in available
        nbs=rows[v]&available
        verify_tree(rows,available-{v},k-1,node['take'])
        verify_tree(rows,available-{v}-nbs,k-len(nbs),node['omit'])


def main():
    rows=json.load(gzip.open(HERE/'results.json.gz'))['graphs']
    certs=json.load(gzip.open(HERE/'integer_certificates.json.gz'))
    for name,record in rows.items():
        path=HERE/'inputs'/name
        assert sha256(path.read_bytes()).hexdigest()==record['source_sha256']
        ids,closed=closed_rows(path)
        assert ids==record['ids']
        n=len(ids)
        allverts=set(range(n))
        graph=[{j for j in ns if (ns-closed[j]) and (closed[j]-ns)} for ns in closed]
        assert sum(map(len,graph))==2*record['conflict_edges']
        selected=set(record['retained'])
        assert all(not (a-selected) for v,a in enumerate(graph) if v not in selected)
        ordinary=set(record['ordinary_cover'])
        assert all(not (a-ordinary-{v}) for v,a in enumerate(closed) if v not in ordinary)
        for key,adj in [('ordinary_matching',closed),('matching',graph)]:
            edges=record[key]
            assert len({v for edge in edges for v in edge})==2*len(edges)
            assert all(a!=b and b in adj[a] for a,b in edges)
        for run in record['orders'].values():
            order=run['order']
            assert len(order)==n and set(order)==allverts
            position={v:i for i,v in enumerate(order)}
            diff=[0]*n
            touched=0
            for v in order:
                end=max((position[j] for j in closed[v] if position[j]>position[v] and closed[v]-closed[j]),default=-1)
                if end>=0:
                    diff[position[v]]+=1
                    diff[end]-=1
                    touched+=1
            assert touched==run['persistent_for_order'] and max(accumulate(diff))==run['recycled_peak']
        if name in certs:
            c=certs[name]
            assert selected==set(c['cover']) and c['upper']==len(selected)
            edges=c['double_matching']
            assert len({a for a,b in edges})==len({b for a,b in edges})==len(edges)
            assert all(b in graph[a] for a,b in edges)
            if (len(edges)+1)//2<len(selected):
                verify_tree(graph,allverts,len(selected)-1,c['refutation'])
        print(name,'source, cover, matching, three interval profiles verified', 'EXACT='+str(len(selected)) if name in certs else 'feasible upper bound')


if __name__=='__main__':
    main()

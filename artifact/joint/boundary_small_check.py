"""Factorial check for the source-containment filter with one external vertex.

Every connected unlabeled 2--4-vertex panel, every possible set of edges to
one external vertex, and all four original feature assignments are examined.
The outside vertex supplies containment context only.
"""
import argparse
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

from allpriority_anchor import solve_panel
from small_exact import canonical_graphs, feature_models, frontier, route_metrics, slots


def check(order_n):
    results = []
    orders = list(permutations(range(order_n)))
    for graph_id, rows in canonical_graphs(order_n):
        channels = feature_models(rows)
        routing = {name: [route_metrics(rows, x, p) for p in orders] for name, x in channels.items()}
        for attach in range(1 << order_n):
            outside = order_n
            context = [row | ({outside} if attach & (1 << u) else set())
                       for u, row in enumerate(rows)]
            keeps = [sum(1 << v for v in row - {u} if context[u] <= context[v])
                     for u, row in enumerate(rows)]
            tagged_masks = tuple(sum(1 << v for v in row - {u} if context[u] - context[v])
                                 for u,row in enumerate(rows))
            minimum_tagged = min(slots(s,tagged_masks) for s in orders)
            min_direct = []
            for p in orders:
                rank = {u: i for i,u in enumerate(p)}
                # Interpret the read test from its two set predicates independently of keeps.
                masks = tuple(sum(1 << v for v in row - {u}
                                  if context[u] - context[v] or any(rank[t] > rank[u] for t in row))
                              for u,row in enumerate(rows))
                min_direct.append(min(slots(s,masks) for s in orders))
            for name,x in channels.items():
                route = routing[name]
                best = min(route)
                expected = frontier([(w,*r) for w,r in zip(min_direct,route)])
                panel = {"closed": rows, "X": x, "graph": str(graph_id), "root": 0,
                         "original_ids": list(range(order_n)), "optimal_peak": best[0]}
                report = solve_panel(panel,60,allowed_directions=keeps)
                actual = [tuple(w["triple"]) for w in report["direct_frontier"]]
                assert actual == expected and report["tagged_lex_opt"] == [minimum_tagged,*best]
                results.append([order_n,graph_id,attach,name,expected,[minimum_tagged,*best]])
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    args = ap.parse_args()
    cases = [row for n in (2,3,4) for row in check(n)]
    assert len(cases) == 464
    data = {"scope":"All 9 connected unlabeled panels on n=2..4; one external vertex with every possible neighborhood among panel vertices; four frozen feature assignments. Full factorial direct and tagged optima versus the restricted-direction solver.",
            "schema":["panel_vertices","canonical_adjacency","external_adjacency","features",
                      "complete_direct_frontier","tagged_lex_opt"],
            "cases":cases, "case_count":len(cases),
            "code_sha256":{n:sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in
                           ("boundary_small_check.py","allpriority_anchor.py","small_exact.py","panel_frontier.py")}}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(data,f,separators=(",",":"))
        f.write("\n")
    print(f"{len(cases)} complete contextual frontiers agree with factorial enumeration.")


if __name__ == "__main__":
    main()

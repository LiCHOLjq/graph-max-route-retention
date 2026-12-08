"""Test the all-priority solver against factorial enumerations and replay its witnesses.

For small graphs the truth source is small_exact.json, produced by independently
enumerating all priority permutations and all execution permutations. For the
18-node graphs this script certifies feasibility and reported values of every
returned frontier witness. Only the search algorithm establishes completeness
on those larger inputs.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from allpriority_anchor import solve_panel

HERE = Path(__file__).resolve().parent


def load(path):
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def small_cases(truth):
    for graph in truth["graphs"]:
        n = graph["n"]
        pairs = list(combinations(range(n), 2))
        mask = graph["upper_adjacency_mask"]
        rows = [{i} for i in range(n)]
        for j, (a, b) in enumerate(pairs):
            if mask & (1 << (len(pairs) - j - 1)):
                rows[a].add(b)
                rows[b].add(a)
        degree = [len(row) - 1 for row in rows]
        features = {
            "constant": [[0] for _ in rows],
            "unique_id": [[i] for i in range(n)],
            "id_parity": [[i % 2] for i in range(n)],
            "degree_neighbor_parity": [[degree[i], sum(degree[j] for j in row if j != i) % 2]
                                       for i, row in enumerate(rows)],
        }
        assert set(features)==set(graph["features"])
        for name, values in features.items():
            baseline = graph["features"][name]
            yield {"closed": rows, "X": values, "graph": f"{n}:{mask}:{name}", "root": 0,
                   "original_ids": list(range(n)), "optimal_slots": baseline["tagged_min_slots"],
                   "optimal_peak": baseline["route_peak_edits_lex_opt"][0]}, baseline


def replay(panel, witness):
    """Execute a direct-row kernel with just-in-time saving before writes.

    Charge distinct live originals via actual allocation/release at their last
    required read. Select physical addresses from the evolving value array,
    scatter-count their writes and compare to a fresh out-of-place calculation.
    """
    closed = [set(row) for row in panel["closed"]]
    x = panel["X"]
    n, channels = len(x), len(x[0])
    priority = list(witness["priority"])
    order = list(witness["execution_certificate"]["execution"])
    assert sorted(priority)==sorted(order)==list(range(n))
    rank = {v:i for i,v in enumerate(priority)}
    pos = {v:i for i,v in enumerate(order)}
    jobs = [[] for _ in range(n)]
    end = {}
    for i,v in enumerate(order):
        for u in sorted(closed[v],key=rank.__getitem__):
            clean = pos[u] >= i
            compatible = (not (closed[u] - closed[v]) and
                          all(rank[u] >= rank[w] for w in closed[u]))
            take_saved = not clean and not compatible
            jobs[i].append((u,take_saved))
            if take_saved:
                end[u] = i
    store, current = {}, [list(row) for row in x]
    occupancies = [0]
    writes = Counter()
    edits = 0
    for i,v in enumerate(order):
        y = []
        for c in range(channels):
            candidates=[((store[u] if saved else current[u])[c], -rank[u], u) for u,saved in jobs[i]]
            value, _, owner = max(candidates)
            expected = max(x[w][c] for w in closed[v])
            maximizers = {w for w in closed[v] if x[w][c]==expected}
            assert (value, owner)==(expected, min(maximizers,key=rank.__getitem__))
            y.append(value)
            writes[owner,c]+=1
            edits+=owner!=min(maximizers)
        for u in list(store):
            if end[u] == i:
                del store[u]
        if v in end:
            store[v] = current[v][:]
        current[v]=y
        occupancies.append(len(store))
    cert = witness["execution_certificate"]
    triple = (max(occupancies), max(writes.values()), edits)
    assert not store and occupancies==cert["after_cut"]
    assert max(occupancies)==cert["slots"]
    assert tuple(witness["triple"])==triple
    return triple


def validate_case(panel, result):
    assert panel["original_ids"] == result["original_ids"]
    front = [replay(panel,w) for w in result["direct_frontier"]]
    assert front == sorted(set(front))
    for p in front:
        assert not any(q != p and all(a<=b for a,b in zip(q,p)) for q in front)
    assert result["direct_min_slots"] == min(p[0] for p in front)
    return front


def check_small(path):
    truth, digest = load(path)
    checked = Counter()
    for panel, expected in small_cases(truth):
        result = solve_panel(panel, 60)
        actual_front = validate_case(panel,result)
        reference = [tuple(t) for t in expected["frontiers"]["direct_free"]]
        assert actual_front == reference, (panel["graph"], actual_front, reference)
        assert result["tagged_lex_opt"] == [expected["tagged_min_slots"], *expected["route_peak_edits_lex_opt"]]
        assert result["direct_slots_at_best_peak_edits"] == expected["direct_free_slots_at_route_opt"]
        for budget in result["budget_table"]:
            capacity = budget["slots_budget"]
            within = [p for p in reference if p[0]<=capacity]
            if budget.get("no_execution"):
                assert not within
            else:
                within = [p for p in within if p[1]<=budget["write_cap"]]
                if budget.get("feasible") is False:
                    assert not within
                else:
                    assert budget["min_edits"]==min(p[2] for p in within)
            checked["reported_budget_rows"]+=1
        checked["witnesses"]+=len(actual_front)
        checked["small_feature_graph_cases"]+=1
    assert checked["small_feature_graph_cases"]==120
    return {**checked,"small_exact_sha256":digest,
            "comparison":"Exact equality of complete direct frontiers, feasible budget minima and tagged lexicographic solutions versus independent factorial-order enumeration."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all",type=Path,help="18-node allpriority JSON report")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--small",type=Path,default=HERE/"results/small_exact.json")
    args=parser.parse_args()
    result={"small":check_small(args.small)}
    if args.all:
        primary, source_digest=load(HERE/"inputs/panels.json")
        records, search_digest=load(args.all)
        assert source_digest==records["panels_sha256"]
        inputs={(p["graph"],p["root"]):p for p in primary}
        seen=set()
        audits=[]
        for record in records["cases"]:
            key=record["graph"],record["root"]
            assert key in inputs and key not in seen
            seen.add(key)
            if "unresolved" in record:
                continue
            front=validate_case(inputs[key],record)
            audits.append({"graph":key[0],"root":key[1],"verified_triples":front})
        assert len(audits)==records["certified_count"]
        assert len(seen)-len(audits)==records["unresolved_count"]
        result["panel_replays"]={"verified_witnesses":sum(len(a["verified_triples"]) for a in audits),
                                 "verified_panels":len(audits),"uncertified_panels":len(seen)-len(audits),
                                 "raw_inputs_sha256":source_digest,"allpriority_sha256":search_digest,
                                 "scope":"Witness feasibility/coordinates/slot occupancy replay; large-panel completeness comes from the all-priority search.",
                                 "cases":audits}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print("Verified:", result["small"]["small_feature_graph_cases"], "small cases,",
          result.get("panel_replays",{}).get("verified_witnesses",0),"large-panel witnesses.")


if __name__=="__main__":
    main()

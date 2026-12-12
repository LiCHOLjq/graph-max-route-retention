"""Replay both panel frontiers after retaining only source-graph containments.

Run on Linux with --cpus 10,11 --out NEW.json. Verify a saved run on any
platform with --verify NEW.json. Each solve has its own single-threaded process.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import runpy
import statistics
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
RULES = ("induced", "source_containment")
THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def read_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare():
    panels_path = HERE / "inputs/panels.json"
    expected = read_json(HERE / "expected_inputs.json")
    assert digest(panels_path) == expected["panels_sha256"]
    panels = read_json(panels_path)
    original_path = HERE / "results/allpriority64.json"
    original = read_json(original_path)
    assert original["panels_sha256"] == expected["panels_sha256"]
    original = {(r["graph"], r["root"]): r for r in original["cases"]}
    source_dir = HERE / "panel_source"
    metadata = read_json(source_dir / "panel_witnesses.json")
    load = runpy.run_path(str(source_dir / "alpha/study.py"))["load"]
    cases = []
    hashes = {}
    for name, record in metadata.items():
        source = source_dir / "alpha/inputs" / record["source"]
        hashes[record["source"]] = digest(source)
        assert hashes[record["source"]] == record["sha256"]
        graph = load(source)
        for p in (row for row in panels if row["graph"] == name):
            ids = p["original_ids"]
            vertices = set(ids)
            neighborhoods = [graph[u] | {u} for u in ids]
            rows = [set(row) for row in p["closed"]]
            assert all({ids[v] for v in row} == vertices & neighborhoods[u]
                       for u, row in enumerate(rows))
            kept = [sum(1 << v for v in row - {u}
                        if neighborhoods[u] <= neighborhoods[v]) for u, row in enumerate(rows)]
            cases.append((p, kept, original[name, p["root"]]))
    assert len(cases) == len(original) == 64
    return cases, {"inputs/panels.json": digest(panels_path),
                   "results/allpriority64.json": digest(original_path), **hashes}


def worker(cpu, seconds):
    import resource
    os.sched_setaffinity(0, {cpu})
    import numpy as np
    from allpriority_anchor import solve_panel
    p, allowed = json.load(sys.stdin)
    start = time.perf_counter()
    result = solve_panel(p, seconds, allowed_directions=allowed)
    elapsed = time.perf_counter() - start
    peak_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    json.dump({"search": result, "wall_seconds": elapsed, "peak_rss_kib": peak_kib,
               "affinity": sorted(os.sched_getaffinity(0)), "numpy": np.__version__}, sys.stdout)


def run_shard(cpu, indexed, seconds):
    env = dict(os.environ, **dict.fromkeys(THREAD_ENV, "1"))
    results = []
    for i, (p, kept, _) in indexed:
        row = {"graph": p["graph"], "root": p["root"]}
        for rule in (RULES if i % 2 == 0 else RULES[::-1]):
            proc = subprocess.run(
                [sys.executable, "-B", str(Path(__file__).resolve()), "--worker",
                 str(cpu), "--seconds", str(seconds)],
                input=json.dumps([p, kept if rule == RULES[1] else None]), text=True,
                capture_output=True, env=env, check=False, timeout=seconds + 120)
            if proc.returncode:
                raise RuntimeError(f"Solver failed for {p['graph']}/{p['root']}/{rule}: {proc.stderr}")
            row[rule] = json.loads(proc.stdout)
        results.append((i, row))
        print(p["graph"], p["root"], "both solved", file=sys.stderr, flush=True)
    return results


def check_witness(p, kept, w, rule):
    """Replay values, physical winners and scratch occupancy without solver tables."""
    rows = [set(vs) for vs in p["closed"]]
    n, x = len(rows), p["X"]
    order = w["execution_certificate"]["execution"]
    priority = w["priority"]
    assert sorted(order) == sorted(priority) == list(range(n))
    rank = {u: i for i, u in enumerate(priority)}
    pos = {u: i for i, u in enumerate(order)}
    direct, saved = set(), set()
    lost = 0
    for v, neighbors in enumerate(rows):
        for u in neighbors:
            if pos[u] >= pos[v]:
                continue
            # Derived afresh from sets and ranks, outside the DP.
            masked = bool(kept[u] & (1 << v))
            safe = rows[u].issubset(neighbors) and max(rows[u], key=rank.get) == u
            if safe and (rule == RULES[0] or masked):
                direct.add((u, v))
                lost += int(not masked)
            else:
                saved.add((u, v))
    expiry = {}
    for u, v in saved:
        expiry[u] = max(expiry.get(u, -1), pos[v])
    current = [list(z) for z in x]
    copies, occupancy, loads = {}, [0], Counter()
    edits = 0
    for i, v in enumerate(order):
        out = []
        for c in range(len(x[v])):
            val, _, owner = max(((copies[u] if (u, v) in saved else current[u])[c],
                                -rank[u], u) for u in rows[v])
            expected = max(x[u][c] for u in rows[v])
            ties = [u for u in rows[v] if x[u][c] == expected]
            assert (val, owner) == (expected, min(ties, key=rank.get))
            out.append(val)
            loads[owner, c] += 1
            edits += owner != min(ties)
        for u in list(copies):
            if expiry[u] == i:
                del copies[u]
        if v in expiry:
            copies[v] = current[v]
        current[v] = out
        occupancy.append(len(copies))
    assert not copies and occupancy == w["execution_certificate"]["after_cut"]
    assert w["triple"] == [max(occupancy), max(loads.values()), edits]
    return len(direct), lost


def audit(cases, records):
    overall, by_source, timing, positive = {}, {}, {}, {}
    assert len(records) == len(cases)
    for (p, kept, archived), row in zip(cases, records):
        name, root = p["graph"], p["root"]
        assert (name, root) == (row["graph"], row["root"])
        assert row["induced"]["search"] == archived
        rows = [set(vs) for vs in p["closed"]]
        eligible_count = sum(rows[u] <= rows[v] for u in range(len(rows)) for v in rows[u] - {u})
        fronts = {}
        for rule in RULES:
            raw = row[rule]
            r = raw["search"]
            assert (name, root) == (r["graph"], r["root"]) and r["original_ids"] == p["original_ids"]
            assert raw["wall_seconds"] > 0 and raw["peak_rss_kib"] > 0 and len(raw["affinity"]) == 1
            assert r["tagged_lex_opt"][1:] == archived["tagged_lex_opt"][1:]
            front = r["direct_frontier"]
            triples = [w["triple"] for w in front]
            assert len(triples) == len(set(map(tuple, triples)))
            assert all(not any(q != t and all(a <= b for a,b in zip(q,t)) for q in triples) for t in triples)
            peak, edits = r["tagged_lex_opt"][1:]
            s = min(t[0] for t in triples)
            sp = min(t[0] for t in triples if t[1] == peak)
            sd = min(t[0] for t in triples if t[1:] == [peak, edits])
            assert s == r["direct_min_slots"] and sd == r["direct_slots_at_best_peak_edits"]
            metrics = Counter(cases=1, tagged_slots=r["tagged_lex_opt"][0],
                              direct_slots=s, direct_peak_slots=sp, direct_route_slots=sd,
                              panels_with_gap=int(s < sd), witnesses=len(front),
                              forwarding_directions=(eligible_count if rule == RULES[0]
                                                     else sum(m.bit_count() for m in kept)))
            if s < sd:
                positive.setdefault(rule, []).append([name, root])
            for w in front:
                reads, lost = check_witness(p, kept, w, rule)
                metrics["live_direct_reads"] += reads
                metrics["live_reads_missing_source_containment"] += lost
                metrics["witnesses_using_missing_containment"] += int(lost > 0)
                if w["triple"] == [sd, peak, edits] and s < sd:
                    metrics["gap_route_witness_using_missing_containment"] += int(lost > 0)
            overall.setdefault(rule, Counter()).update(metrics)
            by_source.setdefault(name, {}).setdefault(rule, Counter()).update(metrics)
            fronts[rule] = triples
        assert all(any(all(a <= b for a,b in zip(old,t)) for old in fronts[RULES[0]])
                   for t in fronts[RULES[1]])
    for rule in RULES:
        timing[rule] = {}
        for k in ("wall_seconds","peak_rss_kib","independent_sets","feasibility_tests"):
            vals = [r[rule][k] if k in r[rule] else r[rule]["search"][k] for r in records]
            timing[rule][k] = {"min": min(vals), "median": statistics.median(vals),
                               "max": max(vals), "sum": sum(vals)}
    return {"overall": overall, "by_source": by_source, "positive_panels": positive,
            "per_panel_distributions": timing}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--verify", type=Path)
    ap.add_argument("--cpus", help="Comma-separated allowed logical CPUs on distinct physical cores")
    ap.add_argument("--seconds", type=int, default=300, help="Per-solve budget checked between searches")
    args = ap.parse_args()
    if args.worker is not None:
        worker(args.worker, args.seconds)
        return
    cases, hashes = prepare()
    if args.verify:
        report = read_json(args.verify)
        assert report["input_sha256"] == hashes and audit(cases, report["cases"]) == report["audit"]
        print("Verified both frontiers, every witness, the induced archive and the audit totals.")
        return
    if sys.platform != "linux" or not args.cpus or args.seconds < 1 or args.out.exists():
        ap.error("Run on Linux with --cpus, positive --seconds and a new output path")
    cpus = [int(i) for i in args.cpus.split(",")]
    assert cpus and len(set(cpus)) == len(cpus) and set(cpus) <= os.sched_getaffinity(0)
    def physical(c):
        topo = Path(f"/sys/devices/system/cpu/cpu{c}/topology")
        return tuple((topo/k).read_text().strip() for k in ("physical_package_id", "core_id"))
    cores = [physical(c) for c in cpus]
    assert len(set(cores)) == len(cpus)
    indexed = list(enumerate(cases))
    started = datetime.now(timezone.utc).isoformat()
    with ThreadPoolExecutor(len(cpus)) as pool:
        workers = [pool.submit(run_shard, cpu, indexed[i::len(cpus)], args.seconds)
                   for i, cpu in enumerate(cpus)]
        records = [r for _,r in sorted(pair for f in workers for pair in f.result())]
    data = {"started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
            "environment": {"platform": platform.platform(), "python": platform.python_version(),
                "model": next(s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                              if s.startswith("model name")), "cpu_ids":cpus, "socket_core_ids":cores,
                "math_threads":dict.fromkeys(THREAD_ENV,1), "per_solve_budget_seconds":args.seconds},
            "limits": "2<=n<=18; n*C<125; at most 16384 eligible independent sets. Cooperative soft timeout.",
            "measurement": "One independent fresh process per panel and rule on Linux. Both rules use the same core per panel. Induced first on even case indices, source first on odd. One wall-time observation per condition covers solve_panel only, including internal tag/route checks. Peak RSS (KiB) is the fresh process lifetime high water through solve, including Python/NumPy; excludes source preparation and independent witness replay in the parent. Two panels can run concurrently if two cores are requested.",
            "scope": "Source containment restricts forwarding directions only; neighborhood reductions, features, locally-last tests, winners and backward objectives remain those of each induced panel. Exact-frontier completeness comes from solver search; replay checks feasibility and coordinates.",
            "input_sha256": hashes, "code_sha256":{f:digest(HERE/f) for f in
                ("allpriority_anchor.py","boundary_audit.py","panel_frontier.py","panel_source/alpha/study.py")},
            "audit":audit(cases,records),"cases":records}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(data,f,separators=(",",":"))
        f.write("\n")
    print(json.dumps(data["audit"]["overall"]))


if __name__ == "__main__":
    main()

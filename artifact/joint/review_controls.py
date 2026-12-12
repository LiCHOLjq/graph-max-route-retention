"""Post hoc checks on the archived full graphs, panels and native timing blocks.

python -B review_controls.py {priority,mask,paired} --out PATH
Each command creates a new JSON. No runtime measurements are made here.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from native_bench import prepare
from workloads import iter_workloads


ROOT = Path(__file__).resolve().parent


def oracle(x, closed, order):
    rank = np.argsort(order)
    winners = np.empty(x.shape,dtype=np.int32)
    maxima = np.empty_like(x)
    for v, neighbors in enumerate(closed):
        row = np.array(sorted(neighbors))
        values = x[row]
        maxima[v] = values.max(axis=0)
        choice = np.where(values == maxima[v],rank[row,None],len(x)).argmin(axis=0)
        winners[v] = row[choice]
    return maxima, winners


def scatter(winners, upstream):
    result = np.zeros_like(upstream)
    np.add.at(result,(winners,np.arange(winners.shape[1])),upstream)
    return result


def priority_report():
    sys.path.insert(0,str(ROOT.parent))
    from experiment import tie_sets
    from retention import _Snapshot
    summaries, orders = [], {}
    for w in iter_workloads():
        if w["family"] != "jq26_full" or w["mode"] == "unique":
            continue
        closed, x = w["closed"], w["X"]
        cap = w["optimal_peak"]
        groups, _, _ = tie_sets([sorted(row) for row in closed],x)
        # Existing greedy tie breaker always picks the smallest feasible ID.
        lex = _Snapshot(len(x),groups,cap).build("lex")
        orders[w["name"]] = lex
        execution = w["orders"]["rcm"]
        _, canonical = oracle(x,closed,w["orders"]["id"])
        entry = dict(name=w["name"], peak_cap=cap, cells=int(x.size), execution="rcm", priorities={})
        for label, order in (("id",w["orders"]["id"]),("minimax",w["orders"]["minimax"]),("lex",lex)):
            _, winners = oracle(x,closed,order)
            peak = max(int(np.bincount(col).max()) for col in winners.T)
            if label != "id" and peak != cap:
                raise ValueError("Returned order missed the independently certified peak.")
            rank = np.argsort(order)
            rows = [sorted(row,key=rank.__getitem__) for row in closed]
            slots = {mode:prepare(closed,rows,execution,rank,mode)[2]
                     for mode in ("original_only","physical","tagged")}
            entry["priorities"][label] = dict(peak=peak, edits=int((winners!=canonical).sum()),slots=slots)
        summaries.append(entry)
    assert len(summaries)==9
    return dict(scope="Fixed RCM writeback. Lex means smallest ID among sources feasible at the certified minimax cap; no edit optimality assumed.",
                cases=summaries, lex_permutations=orders)


def masked_sweep(x, closed, execution, priority):
    n = len(x)
    pos, rank = np.argsort(execution), np.argsort(priority)
    last = np.full(n,-1,dtype=int)
    plans = []
    for t, v in enumerate(execution):
        row = np.array(sorted(closed[v],key=rank.__getitem__))
        earlier = pos[row] < t
        live = np.array([early and closed[u] <= closed[v] for u,early in zip(row,earlier)])
        backed = earlier & ~live
        last[row[backed]] = t
        plans.append((row,live,backed))
    ends = [[] for _ in closed]
    for u,t in enumerate(last):
        if t >= 0:
            ends[t].append(u)
    values = x.copy()
    tape = np.full(x.shape,-1,dtype=np.int32)
    snapshots = {}
    peak, suppressed = 0, 0
    channels = np.arange(x.shape[1])
    for t,(v,(row,live,backed)) in enumerate(zip(execution,plans)):
        candidates = values[row]
        for j in np.flatnonzero(backed):
            candidates[j] = snapshots[row[j]]
        if live.any():
            mask = tape[row[live]] == row[live,None]
            suppressed += mask.size - int(mask.sum())
            candidates[live] = np.where(mask,candidates[live],-np.inf)
        choice = candidates.argmax(axis=0)
        for u in ends[t]:
            del snapshots[u]
        if last[v] >= 0:
            snapshots[v] = values[v].copy()
        peak = max(peak,len(snapshots))
        values[v] = candidates[choice,channels]
        tape[v] = row[choice]
    assert not snapshots
    return values, tape, peak, suppressed


def mask_report():
    archived = [json.loads(s) for s in (ROOT/"results/replays.jsonl").read_text().splitlines()]
    originals = {(r["name"],r["execution"],r["priority"]):r for r in archived}
    report = []
    for w in iter_workloads():
        executions = (("id","archived_optimal") if w["family"]=="jq38_panel" else ("id","rcm","degree"))
        x, closed, orders = w["X"], w["closed"], w["orders"]
        upstream = np.broadcast_to(np.arange(1,len(x)+1)[:,None],x.shape)
        for priority in ("id","minimax"):
            values, winners = oracle(x,closed,orders[priority])
            target_grad = scatter(winners,upstream)
            actual = w.get("upstream")
            for execution in executions:
                pred, dest, peak, rejected = masked_sweep(x,closed,orders[execution],orders[priority])
                record = originals[w["name"],execution,priority]
                errors = dict(value=int((pred!=values).sum()), winner=int((dest!=winners).sum()),
                              gradient=int((scatter(dest,upstream)!=target_grad).sum()),
                              slot=int(peak!=record["modes"]["tagged"]["peak_slots"]))
                if actual is not None:
                    errors["loss_gradient"] = int((scatter(dest,actual)!=scatter(winners,actual)).sum())
                if any(errors.values()):
                    raise ValueError((w["name"],execution,priority,errors))
                report.append(dict(name=w["name"],execution=execution,priority=priority,cells=int(x.size),
                                   peak_slots=peak,suppressed_live_candidates=rejected,errors=errors))
    assert len(originals)==len(report)==334
    return dict(scope="Self-winner predicate is applied only to contained, overwritten live rows; fresh and saved originals always participate. Gradient uses row index plus one; frozen cases also use loss upstream.",
                cases=report)


def sizes(q):
    if "forward_bytes" in q:
        return [q["forward_bytes"], q["with_gradients_bytes"]]
    z = q["buffers_bytes"]
    forward = sum(z[k] for k in ("forward_value_tape_snapshot_scratch","schedule_excluding_csr",
                                  "common_csr_row_ptr","common_csr_columns"))
    return [forward,forward+z["backward_input_gradient"]+z["backward_output_gradient"]]


def paired_report(timings_dir=None):
    if timings_dir is None:
        timings_dir = ROOT / "results"
    result = {}
    for filename, count in (("cpu",7),("native_control",20)):
        raw = json.loads((timings_dir/(filename+".json")).read_text(encoding="utf8"))
        report = []
        for case in raw["cases"]:
            m = case["modes"]
            compared = ("tagged",) if count==7 else ("tagged","self_winner")
            for mode in compared:
                for base in m:
                    if base==mode:
                        continue
                    a,b = m[base],m[mode]
                    name = case["name"] if "name" in case else raw["workload"]
                    group = dict(name=name,execution=case["execution"],priority=case["priority"],
                                 baseline=base,mode=mode,baseline_bytes=sizes(a),mode_bytes=sizes(b),paired={})
                    for metric in ("forward_ns","backward_ns","total_ns"):
                        x = {r["block"]:r[metric] for r in a["blocks"]}
                        y = {r["block"]:r[metric] for r in b["blocks"]}
                        assert x.keys()==y.keys() and len(x)==count
                        delta = [y[i]-x[i] for i in sorted(x)]
                        group["paired"][metric] = dict(delta_ns=delta,
                            q25_median_q75_ns=np.quantile(delta,[.25,.5,.75],method="linear").tolist(),
                            ratio_of_medians=float(np.median(list(y.values()))/np.median(list(x.values()))),
                            mode_slower=sum(v>0 for v in delta))
                    report.append(group)
        result[filename] = report
    return dict(scope="Within-setting, same-campaign block pairs only. Differences are mode minus baseline in nanoseconds; linear-interpolated quartiles use h=(n-1)*p. First byte count includes all forward arrays and plans; second also includes both gradient tensors.",
                campaigns=result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("mask","priority","paired"))
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--timings-dir", type=Path,
                    help="paired mode: directory containing cpu.json and native_control.json (default: results/)")
    opts = ap.parse_args()
    if opts.mode == "paired":
        result = paired_report(opts.timings_dir)
    else:
        if opts.timings_dir is not None:
            ap.error("--timings-dir applies to paired mode")
        result = (mask_report if opts.mode == "mask" else priority_report)()
    with opts.out.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(f"Recorded {opts.mode} results in {opts.out}.")

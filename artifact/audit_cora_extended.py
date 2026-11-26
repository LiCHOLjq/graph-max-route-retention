"""Consolidate post hoc Cora bounds and reconstruct witnesses from features."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from audit_release import from_features, measured_peak, winners_digest
from data import load_graph, load_labels
from experiment import features


def read(path):
    return json.loads(path.read_text())


def audit(directory):
    adj, raw = load_graph("cora")
    features_by_mode, _, _ = features(raw, load_labels("cora"))
    n = len(adj)
    rows = []
    for mode,cap in [("bit1",86),("bit1",127),("bit2",86),("raw16",53)]:
        stem = f"{mode}_{cap}"
        x = features_by_mode[mode]
        original = from_features(adj, x, np.arange(n))
        base = read(directory/f"{stem}.json")
        search = read(directory/f"repair_{stem}.json")
        files = [
            (f"order_{stem}.npz", base["interval"][1], base["interval"][0], "longer_milp"),
            (f"repair_order_{stem}.npz", search["edits"], 0, "local_search"),
        ]
        if mode == "bit1":
            strengthened = read(directory/f"pairs_{stem}.json")
            files.append((f"pair_order_{stem}.npz", strengthened["upper"],
                          strengthened["lower"], "pair_milp"))
        checks = []
        for name, upper, lower, source in files:
            path = directory/name
            with np.load(path,allow_pickle=False) as saved:
                winners = from_features(adj, x, saved["order"])
            actual = measured_peak(winners,n)
            count = int(np.count_nonzero(winners!=original))
            if actual>cap or count!=upper or not 0<=lower<=upper:
                raise ValueError(f"Invalid witness or bound record in {name}")
            checks.append(dict(source=source,order=name,achieved_peak=actual,edits=count,
                               reported_lower=lower,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                               winners_sha256=winners_digest(winners)))
        best = min(checks,key=lambda x:x["edits"])
        lower = max(base["prior_interval"][0], *(v["reported_lower"] for v in checks))
        if lower>best["edits"]:raise ArithmeticError("Incompatible lower and upper bounds")
        rows.append(dict(graph="cora", mode=mode, cap=cap, prior=base["prior_interval"],
                         lower=lower, upper=best["edits"], closed=lower==best["edits"],
                         selected_order=best["order"], cells=int(original.size), checks=checks))
    return dict(status="pass",cases=rows,verified_orders=sum(len(r["checks"]) for r in rows),
                lower_bound_evidence="Numerical MIP dual plus preexisting bounds; witness replay verifies upper bounds.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir",type=Path,default=Path(__file__).parent/"results"/"cora_extended")
    args=p.parse_args()
    result=audit(args.dir)
    (args.dir/"summary.json").write_bytes((json.dumps(result,indent=2)+"\n").encode("utf-8"))
    print([(r["mode"],r["cap"],r["lower"],r["upper"]) for r in result["cases"]])

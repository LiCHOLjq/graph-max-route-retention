"""Reconstruct retained routing results from input features and saved priorities."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from data import load_graph, load_labels
from experiment import features
from holdout_data import load_texas


GRAPHS = ("cora", "citeseer", "cornell", "texas")
MODES = ("bit1", "bit2", "raw16")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def from_features(adj, x, priority):
    n = len(adj)
    priority = np.asarray(priority)
    require(priority.shape == (n,) and priority.dtype.kind in "iu" and
            np.array_equal(np.sort(priority), np.arange(n)), "Invalid source permutation")
    rank = np.empty(n, dtype=np.int64)
    rank[priority] = np.arange(n)
    chosen = []
    for neighbors in adj:
        if not len(neighbors):
            continue
        ordered = neighbors[np.argsort(rank[neighbors])]
        # argmax on priority-sorted source rows picks the earliest co-maximum.
        chosen.append(ordered[np.argmax(x[ordered], axis=0)])
    return np.stack(chosen)


def measured_peak(owners, n):
    return int(max(np.bincount(col, minlength=n).max() for col in owners.T))


def winners_digest(owners):
    return hashlib.sha256(owners.astype("<i4", copy=False).tobytes()).hexdigest()


def read_cases(path, name_field, name):
    records = json.loads(path.read_text(encoding="utf8"))
    rows = {}
    for row in records:
        key = row["mode"], row["cap"]
        require(row[name_field] == name and key[0] in MODES and key not in rows,
                f"Unexpected or duplicate case in {path.name}: {key}")
        rows[key] = row
    return rows


def audit(results):
    exact_files = {f.name for f in results.glob("exact_*.json")}
    require(exact_files == {f"exact_{g}.json" for g in GRAPHS},
            f"Unexpected exact result inventory: {sorted(exact_files)}")
    expected_files = set()
    checks = []
    for name in GRAPHS:
        data = read_cases(results / f"exact_{name}.json", "graph", name)
        history = read_cases(results / f"retention_{name}.json", "name", name)
        require(set(data) == set(history), f"Case inventory mismatch for {name}")
        if name == "texas":
            adj, raw, labels = load_texas()
        else:
            adj, raw = load_graph(name)
            labels = load_labels(name)
        n = len(adj)
        scores, _, _ = features(raw, labels)
        for mode in MODES:
            x = scores[mode]
            canonical = from_features(adj, x, np.arange(n))
            id_peak = measured_peak(canonical, n)
            records = {k: v for (m, k), v in data.items() if m == mode}
            bounds = {v["k_star"] for (m, _), v in history.items() if m == mode}
            require(len(bounds) == 1, f"Missing or inconsistent peak optimum for {name}/{mode}")
            minimum = bounds.pop()
            expected_caps = {minimum}
            if mode == "bit1" and id_peak > minimum + 1:
                expected_caps.add((minimum + id_peak) // 2)
            require(set(records) == expected_caps, f"Cap inventory mismatch for {name}/{mode}")

            archived = results / f"routes_{name}_{mode}.npz"
            if name != "texas" and mode in ("bit1", "bit2"):
                with np.load(archived, allow_pickle=False) as f:
                    require(np.array_equal(f["id"], canonical), f"Bad ID winners: {archived.name}")
            for cap, record in sorted(records.items()):
                prior = history[mode, cap]
                case = f"{name}/{mode}/{cap}"
                require(prior["id_peak"] == id_peak and prior["cells"] == canonical.size,
                        f"Bad canonical measurements: {case}")
                filename = f"best_{name}_{mode}_{cap}.npz"
                expected_files.add(filename)
                with np.load(results / filename, allow_pickle=False) as f:
                    require(set(f.files) == {"order"}, f"Bad priority archive fields: {filename}")
                    w = from_features(adj, x, f["order"])
                actual = measured_peak(w, n)
                changed = int(np.count_nonzero(w != canonical))
                lo, hi = record["combined_lower"], record["combined_upper"]
                require(actual <= cap and min(record["upper"], prior["feasible_edits"]) ==
                        hi == changed, f"Infeasible or wrong edit count: {case}")
                require(0 <= record["lower"] <= record["upper"] and
                        lo == max(record["lower"], prior["lower"]) and 0 <= lo <= hi,
                        f"Invalid lower/upper bookkeeping: {case}")
                require(record["combined_closed"] == (lo == hi), f"Invalid closure flag: {case}")
                require(minimum <= actual <= id_peak, f"Peak outside expected range: {case}")
                checks.append(dict(graph=name, mode=mode, cap=cap, achieved_peak=actual,
                                   id_peak=id_peak, cells=int(w.size), lower=lo, changed=changed,
                                   id_sha256=winners_digest(canonical), best_sha256=winners_digest(w)))
    obtained = {p.name for p in results.glob("best_*.npz")}
    require(obtained == expected_files, f"Extra/missing order files: {obtained ^ expected_files}")
    return dict(status="pass", graph_files=len(exact_files), cases=len(checks),
                order_files=len(obtained), closed=sum(r["changed"] == r["lower"] for r in checks),
                records=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    destination = args.results / "release_audit.json"
    try:
        report = audit(args.results)
    except Exception as exc:
        destination.write_text(json.dumps(dict(status="failed", reason=str(exc))) + "\n", encoding="utf8")
        raise
    destination.write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k != "records"}))

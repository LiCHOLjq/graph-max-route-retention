"""Read-only, standard-library verification of the two recorded revision solves."""

import gzip
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import re
import runpy


HERE = Path(__file__).resolve().parent
RECORDS = HERE / "recorded"
HOLDOUT = HERE.parents[1] / "holdout"
PUBLISHED = {"dwt_1005.mtx.gz": (660, 668), "email-Eu-core.txt.gz": (556, 564)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_hash(path, expected):
    require(sha256(path.read_bytes()).hexdigest() == expected, f"Digest mismatch for {path.name}")


def check_manifest():
    expected = {name + ext for name in PUBLISHED for ext in (".json", ".log")}
    for line in (RECORDS / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        checksum, name = line.split("  ", 1)
        require(name in expected, f"Unexpected or duplicate manifest entry: {name}")
        expected.remove(name)
        check_hash(RECORDS / name, checksum)
    require(not expected, f"Missing entries in digest manifest: {expected}")


def verify_record(name, archived, closed_rows):
    record = json.loads((RECORDS / (name + ".json")).read_bytes())
    require(record["source"] == name and record["study"] == "revision replication", "Record identity")
    for path, field in [(HOLDOUT / "inputs" / name, "source_sha256"),
                        (HOLDOUT / "check.py", "producer_sha256"),
                        (HOLDOUT / "results.json.gz", "archived_results_sha256"),
                        (HERE / "rerun.py", "rerun_sha256")]:
        check_hash(path, record[field])
    require(record["source_sha256"] == archived["source_sha256"], "Archive input digest")
    ids, closed = closed_rows(HOLDOUT / "inputs" / name)
    n = len(ids)
    require(ids == archived["ids"] and n == record["active_vertices"], "Active vertices")
    require(sum(len(ns) - 1 for ns in closed) == 2 * archived["edges"], "Original edge count")
    conflicts = {(u, v) for u, ns in enumerate(closed) for v in ns
                 if u < v and not ns <= closed[v] and not closed[v] <= ns}
    require(len(conflicts) == record["conflict_edges"] == archived["conflict_edges"], "Conflict edges")

    matching = record["matching_indices"]
    require(all(len(edge) == 2 and tuple(sorted(edge)) in conflicts for edge in matching),
            "Matching contains a non-conflict edge")
    require(len({v for edge in matching for v in edge}) == 2 * len(matching), "Matching not disjoint")
    require(len(matching) == record["matching_lower_bound"], "Matching count")
    solver = record["solver"]
    for indices, claimed in [(record["selected_cover_indices"], record["selected_upper_bound"]),
                             (solver["incumbent_cover_indices"], solver["fun"])]:
        cover = set(indices)
        require(len(cover) == len(indices) == claimed and all(0 <= u < n for u in cover), "Cover size")
        require(all(u in cover or v in cover for u, v in conflicts), "Uncovered conflict edge")

    # Restrict text parsing to the native final report; the preceding search
    # progress table may display fractional bounds before integrality tightening.
    log = (RECORDS / (name + ".log")).read_bytes()
    report = log.split(b"Solving report", 1)[1]
    for label, field in [(b"Dual bound", "mip_dual_bound"), (b"Primal bound", "fun")]:
        line = re.search(rb"(?m)^\s*" + label + rb"[ \t]+([\d.eE+\-]+)", report)
        require(line is not None and float(line[1]) == solver[field], "Log and JSON disagree")
    require(b"Time limit reached" in report and "Time limit reached" in solver["message"], "Solver status")
    require(record["rounding_subtraction"] == 1e-5, "Unexpected rounding convention")
    lower = max(len(matching), ceil(solver["mip_dual_bound"] - record["rounding_subtraction"]))
    upper = record["selected_upper_bound"]
    require(lower == record["reported_integer_lower_bound"], "Replication lower endpoint")
    require((lower, upper) == PUBLISHED[name], "Published revision interval")
    require([lower, upper] == record["archived_reported_interval"]
            == [archived["dual_bound"], len(archived["retained"])], "Historical interval")
    print(f"{name}: {len(conflicts)} conflict edges; matching {len(matching)}; "
          f"verified cover {upper}; recorded solver interval [{lower}, {upper}].")


def main():
    check_manifest()
    with gzip.open(HOLDOUT / "results.json.gz", "rt", encoding="utf-8") as f:
        archived = json.load(f)["graphs"]
    closed_rows = runpy.run_path(str(HOLDOUT / "verify.py"))["closed_rows"]
    for name in PUBLISHED:
        verify_record(name, archived[name], closed_rows)
    print("The stronger lower endpoints use the recorded numerical duals. "
          "Independent integer lower bounds from the two matchings are 502 and 418.")


if __name__ == "__main__":
    main()

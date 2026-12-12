"""Cross-check independent experiment outputs and print a compact evidence table."""
from pathlib import Path
import argparse
import hashlib
import json
import math
from collections import Counter
from projection_audit import projection_errors

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--inputs", type=Path, default=ROOT / "inputs",
                        help="rebuilt joint inputs for the independent gradient audit")
    args = parser.parse_args()
    directory = args.results
    def read(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))
    runs = [json.loads(line) for line in (directory / "replays.jsonl").read_text().splitlines()]
    lookup = {(x["name"], x["execution"], x["priority"]): x for x in runs}
    assert len(runs) == len(lookup) == 334
    correct = ("original_only", "physical", "tagged")
    totals = {}
    for case in runs:
        counts = totals.setdefault(case["family"], Counter())
        counts.update(cases=1, cells=case["cells"])
        modes = case["modes"]
        for p in correct:
            assert modes[p]["value_errors"] == modes[p]["winner_errors"] == modes[p]["grad_errors"] == 0
            assert modes[p]["backward_peak"] == case["sync_peak"]
        assert modes["tagged"]["peak_slots"] <= modes["physical"]["peak_slots"] <= modes["original_only"]["peak_slots"]
        naive = modes["value_safe_naive"]
        assert naive["value_errors"] == 0
        for p in ["winner_errors", "traced_winner_errors"]:
            counts[p] += naive[p]
            counts[p + "_cases"] += bool(naive[p])
    cpu = read("cpu.json")
    assert len(cpu["cases"]) == 10
    assert hashlib.sha256((ROOT / "native.cpp").read_bytes()).hexdigest() == cpu["environment"]["cpp_sha256"]
    timing = []
    for group in cpu["cases"]:
        key = (group["name"], group["execution"], group["priority"])
        modes = group["modes"]
        for p in correct:
            a, b = modes[p], lookup[key]["modes"][p]
            assert (a["peak_slots"], a["saved_rows"], a["updated_tag_reads"]) == (
                b["peak_slots"], b["saved_rows"], b["updated_tag_reads"])
        assert all(len(m["blocks"]) == 7 for m in modes.values())
        def forward_bytes(policy):
            b = modes[policy]["buffers_bytes"]
            return sum(b[k] for k in ["forward_value_tape_snapshot_scratch", "schedule_excluding_csr",
                                       "common_csr_row_ptr", "common_csr_columns"])
        timing.append({"case":key,
                       "tagged_to_sync_time":modes["tagged"]["median_total_ns"]/modes["sync"]["median_total_ns"],
                       "tagged_forward_bytes":forward_bytes("tagged"), "sync_forward_bytes":forward_bytes("sync")})
    gradient_records = read("trained_vjp.json")["runs"]
    projection_errors(gradient_records, args.inputs)
    for case in gradient_records:
        main_naive = lookup["cora/trained64",case["execution"],case["priority"]]["modes"]["value_safe_naive"]
        for name, prefix in [("physical_naive", ""), ("traced_naive", "traced_")]:
            row = case["modes"][name]
            assert row["edited_winners"] == main_naive[prefix+"winner_errors"]
            assert math.isclose(row["pool_input_grad_relative_l2"], main_naive[prefix+"actual_grad_relative_l2"],
                                rel_tol=1e-9, abs_tol=1e-12)
        assert case["modes"]["tagged"]["projection_W_grad_relative_l2"] == 0
    panels = read("panel_frontier.json")
    assert sum(p["tagged"]["slots"] for p in panels["cases"]) == panels["all"]["min_tagged_slot_sum"]
    global_result = read("allpriority64.json")
    witness_audit = read("frontier_audit.json")["panel_replays"]
    assert global_result["certified_count"] == witness_audit["verified_panels"] == 64
    assert witness_audit["allpriority_sha256"] == hashlib.sha256((directory / "allpriority64.json").read_bytes()).hexdigest()
    candidate = {(p["graph"],p["root"]):p for p in panels["cases"]}
    exact = Counter()
    for panel in global_result["cases"]:
        points = [tuple(p["triple"]) for p in panel["direct_frontier"]]
        slots = min(p[0] for p in points)
        peak = min(p[1] for p in points)
        peak_slots = min(p[0] for p in points if p[1] == peak)
        edits = min(p[2] for p in points if p[1] == peak)
        route_slots = min(p[0] for p in points if p[1:] == (peak, edits))
        tag_slots, tag_peak, tag_edits = panel["tagged_lex_opt"]
        assert (tag_peak,tag_edits) == (peak,edits)
        assert slots == panel["direct_min_slots"] and route_slots == panel["direct_slots_at_best_peak_edits"]
        p = candidate[panel["graph"],panel["root"]]
        candidate_gap = p["minimum_slots_at_best_peak_and_edits"] > p["minimum_direct_slots"]
        exact.update(count=1, slots=slots, slots_at_peak=peak_slots, slots_at_peak_and_edits=route_slots,
                     tagged=tag_slots, strict=route_slots>slots, peak_cost=peak_slots>slots,
                     retention_cost=route_slots>peak_slots, direct_vs_tagged=route_slots>tag_slots,
                     candidate_and_global=candidate_gap and route_slots>slots)
    small = read("small_exact.json")["aggregate"]
    print(json.dumps(dict(replay=totals, timing=timing, panels=panels["all"],
                          all_priorities=exact, small=small["all"], binary=small["validation"]), indent=2))


if __name__ == "__main__":
    main()

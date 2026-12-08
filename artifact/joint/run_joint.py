"""Replay every pre-specified graph, feature, execution order, and priority."""
import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

from joint_replay import run_case
from workloads import iter_workloads


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/replays.jsonl"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.out.open("x", encoding="utf-8") as out:
        for workload in iter_workloads():
            panel = workload["family"] == "jq38_panel"
            exec_names = ["id", "archived_optimal"] if panel else ["id", "rcm", "degree"]
            for execution in exec_names:
                for priority in ["id", "minimax"]:
                    result = run_case(
                        workload["closed"], workload["X"], workload["orders"][execution],
                        workload["orders"][priority], upstream=workload.get("upstream"),
                    )
                    result.update(name=workload["name"], graph=workload["graph"],
                                  family=workload["family"], mode=workload["mode"],
                                  execution=execution, priority=priority)
                    for policy in ["original_only", "physical", "tagged"]:
                        metrics = result["modes"][policy]
                        assert metrics["value_errors"] == metrics["winner_errors"] == metrics["grad_errors"] == 0
                        assert metrics.get("actual_grad_relative_l2", 0) == 0
                    assert result["modes"]["value_safe_naive"]["value_errors"] == 0
                    if priority == "minimax":
                        assert result["sync_peak"] == workload["optimal_peak"]
                    if execution == "archived_optimal":
                        assert result["modes"]["tagged"]["peak_slots"] == workload["optimal_slots"]
                    print(json.dumps(result, allow_nan=False), file=out, flush=True)
                    count += 1
    assert count == 334, count
    print(json.dumps(dict(records=count, python=sys.version.split()[0], numpy=np.__version__,
                          platform=platform.system(), machine=platform.machine())))


if __name__ == "__main__":
    main()

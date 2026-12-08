"""Re-select panel roots and IDs from raw graphs and recompute the R2 slot optima."""
from hashlib import sha256
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent / "panel_source"


def main():
    primary = runpy.run_path(str(HERE / "alpha/study.py"))
    revision = runpy.run_path(str(HERE / "revision/panels/analyze.py"))
    manifest = json.loads((HERE / "panel_witnesses.json").read_text(encoding="utf8"))
    totals = []
    for case in manifest.values():
        path = HERE / "alpha/inputs" / case["source"]
        if sha256(path.read_bytes()).hexdigest() != case["sha256"]:
            raise ValueError(f"Unexpected source: {path.name}")
        graph = primary["load"](path)
        selected = list(primary["panels"](graph, path.name))
        if [(root, list(ids)) for root, ids in selected] != [
                (p["root"], p["ids"]) for p in case["panels"]]:
            raise ValueError(f"Different panel membership: {path.name}")
        for (_, ids), row in zip(selected, case["panels"]):
            index = {v: i for i, v in enumerate(ids)}
            closed = [{index[z] for z in graph[v] if z in index} | {i} for i, v in enumerate(ids)]
            # This is the value-only lifetime model under which the R2 order
            # was generated, before the four synthetic feature channels exist.
            unsafe = revision["hazard"](closed)
            optimum, order = revision["exact_peak"](unsafe)
            if (optimum != row["optimal_peak"] or order != row["optimal_order"]
                    or revision["feasible_below"](closed, optimum - 1)
                    or revision["rcm_order"](closed) != row["rcm_order"]
                    or sum(len(r) - 1 for r in closed) // 2 != row["edges"]):
                raise ValueError(f"Wrong induced topology or optimal order: {path.name}/{row['root']}")
            totals.append(optimum)
        print(f"Verified 16 raw-source panels: {path.name}", flush=True)
    if len(totals) != 64 or sum(totals) != 146:
        raise ValueError("Wrong panel count or aggregate peak")
    print("64 panel identities, four source graphs and 146 optimal reusable slots verified.")


if __name__ == "__main__":
    main()

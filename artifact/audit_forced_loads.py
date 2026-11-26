"""Post hoc deterministic audit of unavoidable single-winner address loads."""

import argparse
import json
import os
import platform
from pathlib import Path

# The numerical replay is single-threaded. No wall-clock times are compared.
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import scipy

from data import load_graph, load_labels
from experiment import features, peak as frozen_peak, route, tie_sets
from holdout_data import load_texas
from trained_pool_control import (
    SEEDS, adam, backprop, cross_entropy, digest, forward, initial, peak, setup,
)


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ORIGINAL_GRAPHS = ("cora", "citeseer", "cornell")


def read(filename):
    return json.loads((RESULTS / filename).read_text(encoding="utf8"))


def histogram_witness(owners, selected, n):
    """Return [count, source, channel] for the first busiest forced address."""
    channels = owners.shape[1]
    addresses = owners * channels + np.arange(channels)
    counts = np.bincount(addresses[selected], minlength=n*channels)
    busiest = int(counts.argmax())
    return [int(counts[busiest]), busiest // channels, busiest % channels]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def frozen_cases(graph):
    if graph == "texas":
        adj, x, y = load_texas()
        history = {r["mode"]: r for r in read("retention_texas.json") if r["cap"] == r["k_star"]}
        modes = ("bit1", "bit2", "raw16")
    else:
        adj, x = load_graph(graph)
        y = load_labels(graph)
        history = {r["mode"]: r for r in read(graph + ".json")}
        modes = ("bit1", "bit2", "full", "raw16", "unique")
    xs, _, _ = features(x, y)
    n = len(adj)
    degree = np.argsort([len(g) for g in adj], kind="stable")
    rows = []
    for mode in modes:
        edges, _, _ = tie_sets(adj, xs[mode])
        owner = route(n, edges, np.arange(n))
        degree_owner = route(n, edges, degree)
        single = np.array([[len(g) == 1 for g in channel] for channel in edges]).T
        require(np.array_equal(owner[single], degree_owner[single]), f"Singleton mismatch {graph}/{mode}")
        forced, v, c = histogram_witness(owner, single, n)
        observed_id = frozen_peak(owner, n)
        observed_degree = frozen_peak(degree_owner, n)
        prior = history[mode]
        if graph == "texas":
            archived = prior["id_peak"], prior["peaks"]["degree"], prior["k_star"]
        else:
            archived = tuple(prior["peaks"][key] for key in ("id", "degree", "opt"))
            require(int((~single).sum()) == prior["ties"], f"Archived tie count mismatch {graph}/{mode}")
        require((observed_id, observed_degree, forced) == archived, f"Archived peak mismatch {graph}/{mode}")
        rows.append(dict(graph=graph, mode=mode, cells=int(owner.size), singleton_cells=int(single.sum()),
                         forced_peak=forced, witness_source=v, witness_channel=c,
                         id_peak=observed_id, degree_peak=observed_degree, archived_optimum=archived[2]))
    return rows


def training_cases():
    _, x, y, train, _, sources, starts, orders = setup()
    archived = {(r["seed"], r["epoch"]): r for r in read("trained_pool_raw.json")["epochs"]}
    n = x.shape[0]
    degree = orders["degree"]
    degree_rank = np.argsort(degree)
    counts = []
    for seed in SEEDS:
        params = initial(x, y, seed)
        m, v = [[np.zeros_like(p) for p in params] for _ in range(2)]
        for epoch in range(1,26):
            z, pool, owner, mask, logits = forward(x, *params, sources, starts, orders["id"], orders["id"])
            _, degree_pool, degree_owner, _, _ = forward(x, *params, sources, starts, degree_rank, degree)
            require(np.array_equal(pool, degree_pool), "Forward maxima differ")
            _, d_logits = cross_entropy(logits, y, train)
            grads = backprop(x, params[1], d_logits, z, pool, owner)
            active = grads[4] != 0
            single = np.add.reduceat(mask, starts, axis=0) == 1
            forced, source, channel = histogram_witness(owner, single, n)
            active_forced, av, ac = histogram_witness(owner, single & active, n)
            r = archived[seed, epoch]
            require(int((~single).sum()) == r["positive_ties"] + r["zero_ties"]
                    and int((owner != degree_owner).sum()) == r["changed"],
                    f"Archived tie or edit count mismatch {seed}/{epoch}")
            measured = [peak(owner), peak(degree_owner), peak(owner, active), peak(degree_owner, active)]
            require(measured == [r[k] for k in ("id_peak","degree_peak","id_nonzero_peak","degree_nonzero_peak")],
                    f"Archived peak mismatch {seed}/{epoch}")
            require(measured == [forced,forced,active_forced,active_forced], f"Untight bound {seed}/{epoch}")
            counts.append(dict(seed=seed, epoch=epoch, cells=int(pool.size), singleton_cells=int(single.sum()),
                               active_cells=int(active.sum()), active_singleton_cells=int((single & active).sum()),
                               forced_peak=forced, witness_source=source, witness_channel=channel,
                               id_peak=measured[0], degree_peak=measured[1], active_forced_peak=active_forced,
                               active_witness_source=av, active_witness_channel=ac,
                               active_id_peak=measured[2], active_degree_peak=measured[3]))
            adam(params, grads[:2], m, v, epoch)
    require(set(archived) == {(r["seed"], r["epoch"]) for r in counts}, "Snapshot inventory mismatch")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS/"forced_loads.json")
    args = parser.parse_args()
    frozen = [r for g in (*ORIGINAL_GRAPHS, "texas") for r in frozen_cases(g)]
    training = training_cases()
    source_files = [
        "data.py", "experiment.py", "holdout_data.py", "trained_pool_control.py", Path(__file__).name,
        "inputs/cora.tgz", "inputs/citeseer.tgz", "inputs/cornell_out1_node_feature_label.txt",
        "inputs/cornell_out1_graph_edges.txt", "inputs/texas_out1_node_feature_label.txt",
        "inputs/texas_out1_graph_edges.txt", "results/trained_pool_raw.json", "results/retention_texas.json",
        *["results/" + g + ".json" for g in ORIGINAL_GRAPHS],
    ]
    report = dict(
        status="pass", purpose="Post hoc deterministic reconstruction of single-candidate lower bounds. No timings.",
        environment=dict(system=platform.system(), release=platform.release(), architecture=platform.machine(),
                         python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
        witness_indices="Zero-based source IDs after artifact indexing and zero-based channel numbers.",
        active_mask="Exact FP32 nonzero dLoss/dY at the ID snapshot, shared by both priority rules.",
        sources_sha256={f:digest(HERE/f) for f in source_files},
        original_frozen_cases=sum(r["graph"] != "texas" for r in frozen),
        held_out_frozen_cases=sum(r["graph"] == "texas" for r in frozen),
        training_snapshots=len(training), frozen=frozen, training=training,
    )
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    args.out.write_text(payload, encoding="utf8")
    print(f"Verified {len(frozen)} frozen conditions and {len(training)} matched training snapshots.")


if __name__ == "__main__":
    main()

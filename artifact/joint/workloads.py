"""Prepare frozen joint inputs from the release-local primary data, or read the bundle.

python -B workloads.py --build   # after fetch_sources.py; needs NumPy and SciPy
python -B workloads.py --verify  # standalone: needs only numpy and the inputs directory
Add --strict to either command to require the recorded bit patterns even for loss
and upstream derivatives. The default checks these two outputs against a float64
reference computed from the exact archived model ingredients.

iter_workloads() yields dicts; orders are lists from first to last, not inverse ranks.
Each full graph is symmetrized with one self membership at every vertex. Panel
features are controlled stress inputs and are not native node measurements.
"""

from collections import deque
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys
import tarfile
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
J26 = HERE.parent
J38 = HERE / "panel_source"


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_digest(array):
    array = np.asarray(array, dtype=array.dtype.newbyteorder("<"))
    h = hashlib.sha256()
    h.update(json.dumps([array.dtype.str, array.shape]).encode("ascii"))
    h.update(array.tobytes(order="C"))
    return h.hexdigest()


def loss_reference(archive):
    """Compute loss and dLoss/dY in binary64 without invoking a BLAS GEMM."""
    x = archive["x_trained64"]
    nodes, columns = archive["idx"], archive["ptr"]
    train = archive["training_train"]
    labels = archive["training_y"][train]
    head = archive["training_head"].astype(np.float64)
    pool = np.stack([x[nodes[columns[i]:columns[i + 1]]].max(axis=0) for i in train])
    logits = np.einsum("rc,ck->rk", pool.astype(np.float64), head, optimize=False)
    centered = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(centered)
    denom = exp.sum(axis=1)
    row = np.arange(len(train))
    loss = (np.log(denom) - centered[row, labels]).mean()
    dy = exp / denom[:, None]
    dy[row, labels] -= 1
    upstream = np.zeros(x.shape, dtype=np.float64)
    upstream[train] = np.einsum("rk,ck->rc", dy / len(train), head, optimize=False)
    return loss, upstream


def verify_numeric_loss(archive):
    loss, upstream = archive["training_loss"], archive["upstream"]
    expected_loss, expected_upstream = loss_reference(archive)
    if loss.shape != () or loss.dtype != np.float64 or not np.isfinite(loss):
        raise ValueError("Invalid frozen Cora loss shape, dtype or value")
    if (upstream.shape != expected_upstream.shape or upstream.dtype != np.float32
            or not np.isfinite(upstream).all()
            or not np.array_equal(upstream != 0, expected_upstream != 0)):
        raise ValueError("Invalid frozen Cora upstream shape, dtype, values or nonzero support")
    delta = upstream.astype(np.float64) - expected_upstream
    relative_l2 = float(np.sqrt(np.sum(delta**2) / np.sum(expected_upstream**2)))
    loss_error = float(abs(loss - expected_loss))
    if (loss_error > 1.e-7 or relative_l2 > 2.e-6
            or not np.allclose(upstream, expected_upstream, atol=3.e-10, rtol=3.e-6)):
        raise ValueError(f"Frozen Cora loss/upstream outside numerical tolerance: "
                         f"loss error {loss_error:.3g}, max component error "
                         f"{np.max(np.abs(delta)):.3g}, relative L2 {relative_l2:.3g}")
    return {"loss_abs": loss_error, "upstream_max_abs": float(np.max(np.abs(delta))),
            "upstream_relative_l2": relative_l2}


def verify_frozen_arrays(directory, strict=False):
    reference = json.loads((HERE / "expected_inputs.json").read_text(encoding="utf8"))
    diagnostics = {}
    for name, fields in reference["npz"].items():
        with np.load(directory / name, allow_pickle=False) as archive:
            if set(archive.files) != set(fields):
                raise ValueError(f"Input fields differ: {name}")
            for key, expected in fields.items():
                if not strict and name == "cora.npz" and key in ("training_loss", "upstream"):
                    continue
                if array_digest(archive[key]) != expected:
                    raise ValueError(f"Frozen input differs: {name}/{key}")
            if name == "cora.npz":
                diagnostics = verify_numeric_loss(archive)
    if checksum(directory / "panels.json") != reference["panels_sha256"]:
        raise ValueError("Panel topology, inputs or orders differ from the measured panel input")
    return diagnostics


def rcm(closed):
    pending = set(range(len(closed)))
    order = []
    def key(u):
        return len(closed[u]), u
    while pending:
        u = min(pending, key=key)
        pending.remove(u)
        queue = deque([u])
        while queue:
            v = queue.popleft()
            order.append(v)
            neighbors = sorted(pending.intersection(closed[v]), key=key)
            queue.extend(neighbors)
            pending.difference_update(neighbors)
    return order[::-1]


def ordered_inputs(closed, x, archived=None):
    from experiment import tie_sets
    from solver import optimize
    n = len(closed)
    edges, _, _ = tie_sets([np.asarray(sorted(row)) for row in closed], x)
    minimax, k, witness, _ = optimize(n, edges)
    # Every order has a first element of the residual witness. On its
    # heaviest channel all cells confined to that witness must choose it.
    load = np.zeros((n, x.shape[1]), dtype=np.int32)
    members = set(witness)
    for c, groups in enumerate(edges):
        for group in groups:
            if members.issuperset(group):
                load[list(group), c] += 1
    assert min(load[witness].max(axis=1)) == k
    orders = dict(id=list(range(n)), degree=sorted(range(n), key=lambda u: (len(closed[u]),u)),
                  rcm=rcm(closed), minimax=minimax)
    if archived is not None:
        orders["archived_optimal"] = archived
    return orders, {"optimal_peak": int(k), "lower_bound_vertex_set": sorted(witness)}


def original_ids(graph):
    if graph in ("cora", "citeseer"):
        with tarfile.open(J26 / "inputs" / f"{graph}.tgz") as archive:
            rows = archive.extractfile(f"{graph}/{graph}.content").read().splitlines()
    else:
        rows = (J26 / "inputs" / f"{graph}_out1_node_feature_label.txt").read_bytes().splitlines()[1:]
    ids = [r.split(None, 1)[0] for r in rows]
    return [v.decode("ascii") for v in sorted(ids, key=int if all(i.isdigit() for i in ids) else None)]


def open_archive_check(graph, adj, values):
    """Confirm exact match to archived open-neighbourhood ID winners when available."""
    from experiment import route, tie_sets
    result = {}
    for mode in ("bit1", "bit2"):
        path = J26 / "results" / f"routes_{graph}_{mode}.npz"
        if path.exists():
            edges, _, _ = tie_sets(adj, values[mode])
            winners = route(len(adj), edges, list(range(len(adj))))
            with np.load(path, allow_pickle=False) as a:
                if not np.array_equal(winners, a["id"]):
                    raise ValueError(f"Archived open winners disagree for {graph}/{mode}")
            result[mode] = str(path.relative_to(HERE.parent).as_posix())
    return result


def training_control(adj, raw, y):
    from scipy.sparse import csr_matrix
    from trained_pool_control import cross_entropy
    with np.load(J26 / "results" / "trained_pool_parameters.npz", allow_pickle=False) as a:
        normalized = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1.e-20)
        design = csr_matrix(normalized)
        x = np.maximum(design @ a["107_id_w"], 0)
        head = a["107_id_q"]
        train, test = a["train"], a["test"]
        original_pool = np.stack([x[row].max(axis=0) for row in adj])
        assert np.array_equal((original_pool @ head).argmax(axis=1), a["107_id_pred"])
        # Include self at every output. Use this model's loss to derive the actual
        # upstream probe; retaining the old open-neighborhood probe would change it.
        closed_pool = np.maximum(original_pool, x)
        loss, logits_gradient = cross_entropy(closed_pool @ head, y, train)
        upstream = logits_gradient @ head.T
        assert upstream.shape == x.shape and (upstream != 0).any()
        training = dict(head=head, y=y, train=train, test=test, indptr=design.indptr,
                        indices=design.indices, data=design.data,
                        shape=np.asarray(design.shape), loss=np.asarray(loss))
        return x, upstream, training


def pack_full(graph):
    from data import _read
    from holdout_data import load_texas
    from experiment import features

    if graph == "texas":
        adj, raw, y = load_texas()
    else:
        adj, raw, y, _ = _read(graph)
    closed = [set(map(int,row)) | {u} for u,row in enumerate(adj)]
    ids = original_ids(graph)
    assert len(ids) == len(adj)
    vals, _, _ = features(raw,y)
    available = {k: vals[k] for k in ("bit1", "bit2", "unique")}
    records = []
    doc = {"graph": graph, "original_ids": np.asarray(ids), "ptr": np.cumsum([0]+[len(r) for r in closed]),
           "idx": np.asarray([v for row in closed for v in sorted(row)],dtype=np.int32)}
    evidence = open_archive_check(graph, adj, vals)
    if graph == "cora":
        available["trained64"], doc["upstream"], training = training_control(adj, raw, y)
        doc.update({f"training_{k}":v for k,v in training.items()})
    for mode, values in available.items():
        x = values.astype(np.float32)
        if mode == "unique":
            # No tie control: preserve all distinct values. Re-encoding each
            # continuously sampled column by its strict rank is exact for max.
            if not all(np.unique(col).size == len(col) for col in values.T):
                raise ValueError("Unique control contains duplicate values")
            x = np.argsort(np.argsort(values, axis=0),axis=0).astype(np.float32)
        orders, cert = ordered_inputs(closed,x)
        doc[f"x_{mode}"] = x
        for key, order in orders.items():
            doc[f"{mode}_order_{key}"] = np.asarray(order,dtype=np.int32)
        doc[f"{mode}_witness"] = np.asarray(cert["lower_bound_vertex_set"],dtype=np.int32)
        records.append({"mode":mode, "channels":x.shape[1], "optimal_peak":cert["optimal_peak"]})
    path = INPUTS / f"{graph}.npz"
    np.savez_compressed(path,**doc)
    return {"graph":graph,"file":path.name,"sha256":checksum(path),"n":len(adj),
            "open_edges":sum(len(row) for row in adj)//2,"modes":records,
            "verified_original_open_id_routes":evidence}


def panel_features(graph, ids):
    # Share feature values for vertices appearing in multiple panels of one graph.
    return np.array([[hashlib.sha256(f"jointpanel-v1|{graph}|{u}|{c}".encode("ascii")).digest()[0] % 2
                      for c in range(4)] for u in ids], dtype=np.float32)


def pack_panels():
    records = json.loads((J38 / "panel_witnesses.json").read_text(encoding="utf8"))
    primary = runpy.run_path(str(J38 / "alpha/study.py"))
    panels = []
    for graph, record in records.items():
        raw_path = J38 / "alpha/inputs" / record["source"]
        assert checksum(raw_path) == record["sha256"]
        full = primary["load"](raw_path)
        for panel in record["panels"]:
            ids = panel["ids"]
            local = {u:i for i,u in enumerate(ids)}
            closed = [{local[v] for v in full[u] if v in local} | {i} for i,u in enumerate(ids)]
            assert sum(len(row)-1 for row in closed)//2 == panel["edges"]
            x = panel_features(graph,ids)
            orders, cert = ordered_inputs(closed,x,panel["optimal_order"])
            assert orders["rcm"] == panel["rcm_order"]
            panels.append({"graph":graph,"root":panel["root"],"original_ids":ids,
                           "closed":[sorted(row) for row in closed], "X":x.astype(int).tolist(),
                           "orders":orders, **cert, "optimal_slots":panel["optimal_peak"]})
    assert len(panels) == 64
    path = INPUTS / "panels.json"
    # The measured archive ended its sole JSON line with CRLF on every host.
    path.write_bytes((json.dumps(panels,separators=(",",":"))+"\r\n").encode("utf8"))
    return {"file":path.name,"sha256":checksum(path),"n_panels":len(panels),
            "source_graphs":{g:r["source"] for g,r in records.items()}}


def build():
    sys.path.insert(0,str(J26))
    INPUTS.mkdir(parents=True,exist_ok=True)
    full=[]
    for graph in ("cora","citeseer","cornell","texas"):
        full.append(pack_full(graph))
        print(f"Prepared {graph}",flush=True)
    panels = pack_panels()
    files = sorted((J26/"inputs").glob("*.tgz")) + sorted((J26/"inputs").glob("*out1*.txt"))
    files += [J26 / "results/trained_pool_parameters.npz",J38 / "panel_witnesses.json"]
    files += [J38 / "alpha/inputs" / name for name in panels["source_graphs"].values()]
    files += [J26 / x for x in ("experiment.py","data.py","holdout_data.py","solver.py","trained_pool_control.py")]
    files += [J38 / "alpha/study.py"]
    manifest = {
        "full_graphs":full, "panels":panels,
        "primary_inputs_sha256":{p.relative_to(HERE.parent).as_posix():checksum(p) for p in files},
        "features":"Full bit1/bit2 use original ridge scores and train quantiles; unique uses the original unique-control draw's within-column strict ranks. Every stored feature array uses float32. JQ38 panels use four synthetic binary channels from each original source ID and channel, shared across overlapping panels.",
        "trained64":"Cora, archived 107_id training final weights at 25 epochs, ReLU(normalized sparse X @ W), float32. Open-layer predictions verified against the saved vector. Closed-neighbourhood max; dL/dY computed from this changed layer's pooled scores, frozen head and original split, mean training cross entropy. This is a fixed checkpoint transfer, not a new training run.",
        "orders":"id ascending internal ID, degree ascending closed degree then ID, RCM ascending degree/ID BFS then reverse, minimax exact JQ26 shared-source order recalculated on closed neighborhoods (no edit-count optimality guarantee), archived_optimal JQ38 minimum reusable-slot order (18-vertex panels only). The residual vertex set alone certifies the write-peak lower bound.",
        "scope":"Original edge processing retained; then self included on every vertex, including isolated vertices. Analyze each panel as an induced graph. Source panel memberships may overlap; cases are descriptive, not independently sampled runs.",
    }
    (INPUTS/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf8")


def iter_workloads():
    manifest = json.loads((INPUTS / "manifest.json").read_text(encoding="utf8"))
    for graph in manifest["full_graphs"]:
        path = INPUTS / graph["file"]
        if checksum(path) != graph["sha256"]:
            raise ValueError(f"Unexpected hash of {path.name}")
        with np.load(path, allow_pickle=False) as arr:
            ptr,idx = arr["ptr"],arr["idx"]
            closed = [set(map(int,idx[a:b])) for a,b in zip(ptr,ptr[1:])]
            for row in graph["modes"]:
                mode = row["mode"]
                names = ("id","degree","rcm","minimax")
                orders = {key:arr[f"{mode}_order_{key}"].tolist() for key in names}
                trained = mode=="trained64"
                yield {"name":f"{graph['graph']}/{mode}", "family":"jq26_full", "graph":graph["graph"],
                       "n":len(closed),"mode":mode, "closed":closed, "X":arr[f"x_{mode}"],
                       "original_ids":arr["original_ids"].tolist(), "orders":orders,
                       "optimal_peak":row["optimal_peak"], "optimal_slots":None,
                       "lower_bound_vertex_set":arr[f"{mode}_witness"].tolist(),
                       "upstream":arr["upstream"] if trained else None,
                       "training":{k[9:]:arr[k] for k in arr.files if k.startswith("training_")} if trained else None}
    p = INPUTS / manifest["panels"]["file"]
    if checksum(p) != manifest["panels"]["sha256"]:
        raise ValueError(f"Unexpected hash of {p.name}")
    for rec in json.loads(p.read_text(encoding="utf8")):
        yield {**rec, "name":f"{rec['graph']}/{rec['root']}/panel_bit1",
               "family":"jq38_panel", "mode":"panel_bit1", "n":len(rec["closed"]),
               "closed":[set(r) for r in rec["closed"]],"X":np.asarray(rec["X"],dtype=np.float32),
               "upstream":None, "training":None}


def verify(strict=False):
    diagnostics = verify_frozen_arrays(INPUTS, strict)
    count=0
    for w in iter_workloads():
        n = w["n"]
        assert w["X"].shape[0] == len(w["closed"]) == n == len(set(w["original_ids"]))
        assert all(i in row and all(i in w["closed"][j] for j in row) for i,row in enumerate(w["closed"]))
        for order in w["orders"].values():
            assert sorted(order)==list(range(n))
        count+=1
    assert count == 77
    print(f"Verified {count} bundled cases")
    print("Frozen Cora vs binary64 reference:", json.dumps(diagnostics, sort_keys=True))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--build",action="store_true")
    group.add_argument("--verify",action="store_true")
    parser.add_argument("--strict", action="store_true", help="require every archived array digest")
    args=parser.parse_args()
    if args.build:
        # Build and check all five files before making any of them visible.
        if INPUTS.exists():
            parser.error("inputs/ already exists. Use --verify or build in a fresh checkout.")
        destination = INPUTS
        with tempfile.TemporaryDirectory(dir=HERE) as scratch:
            INPUTS = Path(scratch) / "inputs"
            build()
            verify_frozen_arrays(INPUTS, args.strict)
            INPUTS.rename(destination)
        INPUTS = destination
    verify(args.strict)

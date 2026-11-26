"""Load local attributed graphs for the neighborhood pooling experiments."""

import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np


INPUTS = Path(__file__).resolve().parent / "inputs"
NAMES = ("cora", "citeseer", "cornell")
GEOM_COMMIT = "1124af17444d7fd09686504ec46caa3f39f4f632"


def _read(name):
    origins = {}
    labels = {}
    if name in ("cora", "citeseer"):
        source = INPUTS / f"{name}.tgz"
        origins[source] = f"https://linqs-data.soe.ucsc.edu/public/lbc/{name}.tgz"
        with tarfile.open(source) as archive:
            content = archive.extractfile(f"{name}/{name}.content").read().splitlines()
            raw_edges = archive.extractfile(f"{name}/{name}.cites").read().splitlines()
        feature_rows = {}
        for line in content:
            node, tail = line.split(maxsplit=1)
            values, label = tail.rsplit(maxsplit=1)
            if node in feature_rows:
                raise ValueError(f"Duplicate node {node!r}")
            feature_rows[node] = np.fromstring(values, dtype=np.float32, sep=" ")
            labels[node] = label
    elif name == "cornell":
        edge_file = "out1_graph_edges.txt"
        feature_file = "out1_node_feature_label.txt"
        base = f"https://raw.githubusercontent.com/bingzhewei/geom-gcn/{GEOM_COMMIT}/new_data/cornell"
        for file in (edge_file, feature_file):
            origins[INPUTS / f"cornell_{file}"] = f"{base}/{file}"
        content = (INPUTS / f"cornell_{feature_file}").read_bytes().splitlines()[1:]
        raw_edges = (INPUTS / f"cornell_{edge_file}").read_bytes().splitlines()[1:]
        feature_rows = {}
        for line in content:
            node, values, label = line.split(b"\t")
            if node in feature_rows:
                raise ValueError(f"Duplicate node {node!r}")
            feature_rows[node] = np.fromstring(values, dtype=np.float32, sep=",")
            labels[node] = label
    else:
        raise ValueError(f"Unknown graph {name!r}; choose from {NAMES}")

    # CiteSeer has alphanumeric source IDs. Use lexicographic byte order for it
    # and natural numeric order for all-numeric source IDs.
    numeric = all(key.isdigit() for key in feature_rows)
    nodes = sorted(feature_rows, key=int if numeric else None)
    ids = {node: position for position, node in enumerate(nodes)}
    features = np.stack([feature_rows[node] for node in nodes])
    classes = sorted(set(labels.values()))
    class_codes = {value: code for code, value in enumerate(classes)}
    y = np.array([class_codes[labels[node]] for node in nodes], dtype=np.int64)
    neighbors = [set() for _ in nodes]
    missing = loops = duplicates = 0
    for line in raw_edges:
        src, dst = line.split()
        if src not in ids or dst not in ids:
            missing += 1
            continue
        u, v = ids[src], ids[dst]
        if u == v:
            loops += 1
            continue
        if v in neighbors[u]:
            duplicates += 1
            continue
        neighbors[u].add(v)
        neighbors[v].add(u)
    rows = [np.array(sorted(row), dtype=np.int64) for row in neighbors]
    details = {
        "sources": {f.name: {"url": url, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
                    for f, url in origins.items()},
        "nodes": len(rows), "features": features.shape[1],
        "raw_edge_rows": len(raw_edges), "missing_endpoint_rows": missing,
        "self_loop_rows": loops, "duplicate_or_reverse_rows": duplicates,
        "undirected_edges": sum(map(len, rows)) // 2,
        "isolated_nodes": sum(len(row) == 0 for row in rows),
        "numeric_source_id_order": numeric, "max_degree": max(map(len, rows)),
        "feature_nonzeros": int(np.count_nonzero(features)),
        "feature_values": np.unique(features).tolist(),
        "label_code_to_source_value": [value.decode("ascii") for value in classes],
    }
    return rows, features, y, details


def load_graph(name):
    """Return (sorted distinct neighbors, raw dense float32 node features)."""
    rows, features, _, _ = _read(name)
    return rows, features


def load_labels(name):
    """Return integer labels in feature row order (lexicographic source codes)."""
    return _read(name)[2]


if __name__ == "__main__":
    manifest = {
        "data_provenance": {
            "cora_citeseer": "LINQS linked-citation benchmark distributions. Texts are represented by original word-presence indicators.",
            "cornell": "Cornell WebKB hyperlink data as distributed with Geom-GCN (Pei et al., ICLR 2020).",
            "original_webkb": "https://www.cs.cmu.edu/afs/cs.cmu.edu/project/theo-20/www/data/",
            "geom_gcn": "https://openreview.net/forum?id=S1e2agrFvS",
        },
        "transformation": "Index feature-bearing nodes in sorted source-ID order. Omit edges with missing endpoint features and self-loops, symmetrize and deduplicate. Keep isolated and all-zero-feature nodes. Preserve source feature values. Labels are coded separately in lexicographic order.",
        "graphs": {name: _read(name)[3] for name in NAMES},
    }
    print(json.dumps(manifest, indent=2))

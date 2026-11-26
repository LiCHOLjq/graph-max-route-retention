"""Hash-verified Geom-GCN Texas snapshot for the routing-retention holdout."""
from hashlib import sha256
from pathlib import Path

import numpy as np


SOURCE = ("https://raw.githubusercontent.com/bingzhewei/geom-gcn/"
          "1124af17444d7fd09686504ec46caa3f39f4f632/new_data/texas/")
SHA256 = {
    "out1_node_feature_label.txt": "cf5a3ca346cdd1210b8342e22517fcbbdae658065b7a3145f59350e50e6236a3",
    "out1_graph_edges.txt": "0fe85183243a78cbee9b85a684f8240963d04d1020d10e9cd2b8cfb25e33b476",
}


def _lines(name):
    contents = (Path(__file__).parent / "inputs" / ("texas_" + name)).read_bytes()
    if sha256(contents).hexdigest() != SHA256[name]:
        raise ValueError(f"Unexpected byte digest for {name} from {SOURCE}{name}")
    return contents.splitlines()[1:]


def load_texas():
    """Return undirected sorted neighbor arrays, float32 features, and class codes."""
    documents, labels = {}, {}
    for line in _lines("out1_node_feature_label.txt"):
        node, values, label = line.split(b"\t")
        if node in documents:
            raise ValueError(f"Duplicate Texas node ID {node!r}")
        documents[node] = np.fromstring(values, dtype=np.float32, sep=",")
        labels[node] = label
    # Texas and Cornell have numeric IDs. Use the original numeric order,
    # preserving isolated vertices and their features.
    ids = sorted(documents, key=int)
    index = {node: v for v, node in enumerate(ids)}
    classes = {label: c for c, label in enumerate(sorted(set(labels.values())))}
    x = np.stack([documents[node] for node in ids])
    y = np.array([classes[labels[node]] for node in ids], dtype=np.int64)
    neighbors = [set() for _ in ids]
    for line in _lines("out1_graph_edges.txt"):
        u, v = line.split()
        if u in index and v in index and u != v:
            neighbors[index[u]].add(index[v])
            neighbors[index[v]].add(index[u])
    return [np.asarray(sorted(row), dtype=np.int64) for row in neighbors], x, y

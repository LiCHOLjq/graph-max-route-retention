"""Check whether the normalization used in the Cora training control merged any rows."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from data import INPUTS, load_graph


def partition(rows):
    """Number classes in vertex order so equal label lists imply equal partitions."""
    labels = {}
    return [labels.setdefault(row.tobytes(), len(labels)) for row in rows]


def audit():
    _, raw = load_graph("cora")
    assert np.all((raw == 0) | (raw == 1))
    lengths = np.linalg.norm(raw, axis=1, keepdims=True)
    normalized = raw / np.maximum(lengths, 1.e-20)
    raw_classes = partition(raw)
    assert np.array_equal(raw != 0, normalized != 0)
    assert raw_classes == partition(normalized)
    counts = Counter(raw_classes)
    repeated = [size for size in counts.values() if size > 1]
    return {
        "input_sha256": sha256((INPUTS / "cora.tgz").read_bytes()).hexdigest(),
        "vertices": raw.shape[0],
        "word_indicators": raw.shape[1],
        "zero_rows": int(np.count_nonzero(lengths == 0)),
        "distinct_word_vectors": len(counts),
        "repeated_vectors": len(repeated),
        "vertices_with_repeated_vectors": sum(repeated),
        "size_distribution_of_repeated_classes": dict(sorted(Counter(repeated).items())),
        "same_supports_and_equality_classes_after_fp32_normalization": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(), indent=2) + "\n"
    if args.out:
        args.out.write_text(result, encoding="utf-8")
    else:
        print(result, end="")

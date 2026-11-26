"""Post hoc duplicate-document diagnostic on the released Cora training trajectories."""
import json
import numpy as np
from trained_pool_control import (
    OUT, SEEDS, adam, backprop, cross_entropy, digest, forward, initial, setup,
)


def main():
    adj, x, y, train, _, src, starts, orders = setup()
    raw = json.loads((OUT / "trained_pool_raw.json").read_text())
    recorded = {(r["seed"], r["epoch"]): r for r in raw["epochs"]}
    # Compare both nonzero column indices and bitwise FP32 normalized values.
    signatures, groups = {}, []
    for i in range(x.shape[0]):
        span = slice(x.indptr[i], x.indptr[i+1])
        signature = (x.indices[span].tobytes(), x.data[span].tobytes())
        groups.append(signatures.setdefault(signature, len(signatures)))
    groups = np.array(groups)
    degree_key = np.argsort(orders["degree"])
    ordered = [v[np.argsort(degree_key[v])] for v in adj]
    channels = np.arange(64)
    audit = []
    final_checks = []
    with np.load(OUT / "trained_pool_parameters.npz", allow_pickle=False) as saved:
        for seed in SEEDS:
            params = initial(x, y, seed)
            m, v = [[np.zeros_like(p) for p in params] for _ in range(2)]
            for epoch in range(1, 26):
                z, pool, id_owner, _, logits = forward(x, *params, src, starts, orders["id"], orders["id"])
                h = np.maximum(z, 0)
                owners_id = np.stack([nb[h[nb].argmax(axis=0)] for nb in adj])
                owners_deg = np.stack([nb[h[nb].argmax(axis=0)] for nb in ordered])
                assert np.array_equal(owners_id, id_owner)
                positive = h[owners_id, channels] > 0
                changed = owners_id != owners_deg
                mask = changed & positive
                assert int(changed.sum()) == recorded[seed, epoch]["changed"]
                assert int(mask.sum()) == recorded[seed, epoch]["changed_positive"]
                equal = groups[owners_id] == groups[owners_deg]
                audit.append(dict(seed=seed, epoch=epoch, changed_positive=int(mask.sum()),
                                  changed_positive_equal_input=int((mask & equal).sum())))
                _, dlogits = cross_entropy(logits, y, train)
                grads = backprop(x, params[1], dlogits, z, pool, owners_id)
                adam(params, grads[:2], m, v, epoch)
            assert np.array_equal(params[0], saved[f"{seed}_id_w"])
            assert np.array_equal(params[1], saved[f"{seed}_id_q"])
            change = np.max(np.abs(saved[f"{seed}_degree_w"] - params[0]))
            pdiff = np.count_nonzero(saved[f"{seed}_degree_pred"] != saved[f"{seed}_id_pred"])
            final_checks.append(dict(seed=seed, max_abs_paired_projection_difference=float(change),
                                     final_paired_prediction_differences=int(pdiff)))
    result = dict(status="pass", analysis="post hoc", normalized_unique_rows=len(signatures),
                  saved_raw_sha256=digest(OUT / "trained_pool_raw.json"),
                  records=audit, final=final_checks,
                  changed_positive=sum(r["changed_positive"] for r in audit),
                  changed_positive_equal_input=sum(r["changed_positive_equal_input"] for r in audit))
    (OUT / "trained_pool_duplicates.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result["changed_positive_equal_input"], "/", result["changed_positive"], flush=True)


if __name__ == "__main__":
    main()

"""Independent frozen-Cora gradient audit. Uses NumPy, without the VJP producer."""
from itertools import product
from pathlib import Path

import numpy as np

from workloads import verify_frozen_arrays


def winning_sources(x, maximum, neighbors, neighborhoods, execution, priority):
    """Use synchronous maxima for eligible live reads and propagate only source IDs."""
    n, width = x.shape
    channel = np.arange(width)
    rank, position = np.argsort(priority), np.argsort(execution)
    reference, physical, traced, tagged = (np.empty(x.shape, dtype=np.int32) for _ in range(4))
    for v in execution:
        row = neighbors[v]
        original = x[row]
        source_rank = rank[row, None]
        ref_index = np.where(original == maximum[v], source_rank, n).argmin(axis=0)
        reference[v] = row[ref_index]

        live = np.array([position[u] < position[v] and neighborhoods[u] <= neighborhoods[v]
                         for u in row])
        values = original.copy()
        values[live] = maximum[row[live]]
        if not np.array_equal(values.max(axis=0), maximum[v]):
            raise ValueError("Value-safe oracle failed to reproduce a pooled row")
        matches = values == maximum[v]
        index = np.where(matches, source_rank, n).argmin(axis=0)
        physical[v] = row[index]
        traced[v] = physical[v]
        inherited = live[index]
        traced[v, inherited] = traced[physical[v, inherited], channel[inherited]]

        donors = np.broadcast_to(row[:, None], values.shape).copy()
        donors[live] = tagged[row[live]]
        tagged_index = np.where(matches, rank[donors], n).argmin(axis=0)
        tagged[v] = donors[tagged_index, channel]
    if not np.array_equal(tagged, reference):
        raise ValueError("Tagged audit selected different original sources")
    return reference, {"physical_naive": physical, "traced_naive": traced, "tagged": tagged}


def derivatives(winners, upstream, positive, term_rows, terms, term_values, dimension):
    """Reduce receivers by winning source, then CSR contributions by original term."""
    n, width = upstream.shape
    activation_grad = np.column_stack([
        np.bincount(winners[:, c], weights=upstream[:, c], minlength=n) for c in range(width)
    ])
    preactivation_grad = activation_grad * positive
    weight_grad = np.column_stack([
        np.bincount(terms, weights=term_values * preactivation_grad[term_rows, c],
                    minlength=dimension) for c in range(width)
    ])
    return activation_grad, preactivation_grad, weight_grad


def projection_errors(records, inputs):
    """Recompute all six order pairs independently and check the reported errors."""
    verify_frozen_arrays(inputs)
    keys = {(r["execution"], r["priority"]) for r in records}
    if len(records) != 6 or keys != set(product(("id", "degree", "rcm"), ("id", "minimax"))):
        raise ValueError("Expected the six distinct archived order pairs")

    with np.load(Path(inputs) / "cora.npz", allow_pickle=False) as data:
        x, upstream = data["x_trained64"], data["upstream"].astype(np.float64)
        ptr, idx = data["ptr"], data["idx"]
        neighbors = [idx[a:b] for a, b in zip(ptr, ptr[1:])]
        neighborhoods = [set(row) for row in neighbors]
        maximum = np.stack([x[row].max(axis=0) for row in neighbors])
        term_rows = np.repeat(np.arange(len(x)), np.diff(data["training_indptr"]))
        gradient_args = (upstream, x > 0, term_rows, data["training_indices"],
                         data["training_data"].astype(np.float64), int(data["training_shape"][1]))
        metrics = ("pool_input_grad_relative_l2", "pre_relu_grad_relative_l2",
                   "projection_W_grad_relative_l2")
        largest_difference = 0.0
        for record in records:
            execution, priority = record["execution"], record["priority"]
            sync, modes = winning_sources(
                x, maximum, neighbors, neighborhoods, data["trained64_order_" + execution],
                data["trained64_order_" + priority])
            reference = derivatives(sync, *gradient_args)
            if set(record["modes"]) != set(modes):
                raise ValueError(f"Unexpected VJP modes in {execution}/{priority}")
            for mode, winners in modes.items():
                observed = derivatives(winners, *gradient_args)
                for field, measured, baseline in zip(metrics, observed, reference):
                    ratio = float(np.linalg.norm(measured - baseline) / np.linalg.norm(baseline))
                    reported = record["modes"][mode][field]
                    if mode == "tagged":
                        agrees = ratio == reported == 0.0
                    else:
                        # Accounts for archived vs local FP32 upstream rounding
                        # and FP64 reduction order at nearly cancelling gradients.
                        agrees = np.isclose(reported, ratio, atol=1.e-12, rtol=2.e-6)
                    if not agrees:
                        raise ValueError(f"{execution}/{priority}/{mode}/{field}: "
                                         f"reported {reported}, independently obtained {ratio}")
                    largest_difference = max(largest_difference, abs(ratio - reported))
    return largest_difference

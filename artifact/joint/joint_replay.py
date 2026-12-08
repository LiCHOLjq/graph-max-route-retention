"""Replay synchronized and in-place closed-neighborhood max and its winner tape.

run_case takes independent row execution and source priority permutations. The
first source in priority wins ties. Quantities ending in _f32_i32 model a
float32 value and int32 source ID per cell, irrespective of the host dtype.
The validation arrays, common accumulator and schedule metadata are excluded
from this logical payload. Counters are not measurements of traffic or RSS.
"""
import numpy as np


def _reverse(winners, upstream):
    n, channels = winners.shape
    loads = np.zeros((n, channels), dtype=np.int64)
    grad = np.zeros((n, channels), dtype=upstream.dtype)
    indices = (winners, np.arange(channels))
    np.add.at(loads, indices, 1)
    np.add.at(grad, indices, upstream)
    return int(loads.max()), grad


def _relative_l2(actual, expected):
    diff = float(np.linalg.norm(actual - expected))
    norm = float(np.linalg.norm(expected))
    if norm == 0:
        return 0.0 if diff == 0 else None
    return diff / norm


def run_case(closed, x, execution, priority, *, details=False, upstream=None):
    """Return oracle, sync_peak, sync_ref_edits, and a modes dict.

    Modes are original_only, physical, value_safe_naive, and tagged. The
    physical mode reads an updated donor if contained and locally last in
    priority. The naive mode uses value-safe reads with physical-ID selection.
    Its winner_errors track current donor addresses, traced_winner_errors
    track original source IDs reached by differentiating that in-place trace.
    Tagged gathers the origin ID from each updated donor's own output tape;
    its winner_errors are against the synchronous original-source IDs.

    With details=True, oracle and modes additionally contain values, winners,
    gradient (for g[r,c]=r+1), and, when supplied, actual_gradient.
    Modes also expose traced_winners, traced_gradient, slot_profile. Each
    cell of upstream, if supplied, applies to its output row and channel.
    saved_reads, updated_reads and fresh_reads are row reads; updated_tag_reads
    counts source IDs read (one per channel for each updated-row read).
    """
    closed = [set(map(int, row)) for row in closed]
    x = np.asarray(x)
    if x.ndim != 2 or min(x.shape) < 1 or len(closed) != x.shape[0]:
        raise ValueError("x must have positive n rows and C channels")
    if x.dtype.kind not in "iufb" or not np.isfinite(x).all():
        raise ValueError("x must contain finite real values")
    n, channels = x.shape
    vertices = set(range(n))
    if any(v not in row or not row <= vertices for v, row in enumerate(closed)):
        raise ValueError("each neighborhood must include self and known vertices")
    if any(v not in closed[u] for v, row in enumerate(closed) for u in row):
        raise ValueError("the graph must be undirected")
    execution, priority = list(map(int, execution)), list(map(int, priority))
    for order in (execution, priority):
        if len(order) != n or set(order) != vertices:
            raise ValueError("execution and priority must be permutations")
    rank = np.empty(n, dtype=np.intp)
    rank[priority] = np.arange(n)
    pos = np.empty(n, dtype=np.intp)
    pos[execution] = np.arange(n)
    cols = np.arange(channels)
    rows = [np.array(sorted(row, key=rank.__getitem__), dtype=np.intp)
            for row in closed]
    locally_last = [row[-1] == v for v, row in enumerate(rows)]
    orig_elems = n * channels
    positive = np.broadcast_to(np.arange(1, n + 1, dtype=np.int64)[:, None],
                               x.shape)
    if upstream is not None:
        upstream = np.asarray(upstream, dtype=np.float64)
        if upstream.shape != x.shape or not np.isfinite(upstream).all():
            raise ValueError("upstream must match x and contain finite values")

    # Independent out-of-place oracle. Kept input and output do not alias.
    expected = np.empty_like(x)
    winners = np.empty((n, channels), dtype=np.intp)
    tie_cells = ref_edits = 0
    for v, row in enumerate(rows):
        values = x[row]
        win = values.argmax(axis=0)
        expected[v] = values[win, cols]
        winners[v] = row[win]
        tied = values == expected[v]
        tie_cells += int(np.count_nonzero(tied.sum(axis=0) > 1))
        id_winner = np.where(tied, row[:, None], n).min(axis=0)
        ref_edits += int(np.count_nonzero(winners[v] != id_winner))
    peak, grad0 = _reverse(winners, positive)
    actual0 = _reverse(winners, upstream)[1] if upstream is not None else None
    oracle = {"backward_peak": peak, "tie_cells": tie_cells,
              "training_peak_bytes_f32_i32": 12 * orig_elems}
    if details:
        oracle.update(values=expected.tolist(), winners=winners.tolist(),
                      gradient=grad0.tolist())
        if actual0 is not None:
            oracle["actual_gradient"] = actual0.tolist()

    modes = {}
    # Each row selection is fixed before reading any input. Independent full
    # copies below are checker bookkeeping, not counted in any logical policy.
    for mode in ("original_only", "physical", "value_safe_naive", "tagged"):
        last = np.full(n, -1, dtype=np.intp)
        snapshot_indices = [[] for _ in range(n)]
        live_indices = [[] for _ in range(n)]
        for v in execution:
            for j, u in enumerate(rows[v]):
                if pos[u] >= pos[v]:
                    continue
                safe = mode != "original_only" and closed[u] <= closed[v]
                if mode == "physical":
                    safe = safe and locally_last[u]
                if safe:
                    live_indices[v].append(j)
                else:
                    snapshot_indices[v].append(j)
                    last[u] = pos[v]
        release = [[] for _ in range(n)]
        for u, at in enumerate(last):
            if at >= 0:
                release[at].append(u)

        current = x.copy()
        used_winner = np.full((n, channels), -1, dtype=np.intp)
        trace = np.full((n, channels), -1, dtype=np.intp)
        snapshots = {}
        peak_slots = saved_reads = updated_reads = fresh_reads = 0
        profile = []
        for i, v in enumerate(execution):
            row = rows[v]
            # Checker gathers into a temporary matrix. Logical schedules can
            # stream comparisons into one value/ID accumulator, as in JQ38.
            values = current[row]
            origins = np.broadcast_to(row[:, None], values.shape).copy()
            for j in snapshot_indices[v]:
                values[j] = snapshots[row[j]]
            for j in live_indices[v]:
                origins[j] = trace[row[j]]
            saved_reads += len(snapshot_indices[v])
            updated_reads += len(live_indices[v])
            fresh_reads += len(row) - len(snapshot_indices[v]) - len(live_indices[v])
            if mode == "tagged":
                best_value = values.max(axis=0)
                win = np.where(values == best_value, rank[origins], n).argmin(axis=0)
                chosen = origins[win, cols]
            else:
                win = values.argmax(axis=0)
                best_value = values[win, cols]
                chosen = row[win]
            for u in release[i]:
                del snapshots[u]
            if last[v] >= 0:
                snapshots[v] = current[v].copy()
            peak_slots = max(peak_slots, len(snapshots))
            if details:
                profile.append(len(snapshots))
            current[v] = best_value
            used_winner[v] = chosen
            trace[v] = origins[win, cols]
        if snapshots:
            raise AssertionError("unreleased originals after final write")
        route_peak, grad = _reverse(used_winner, positive)
        trace_peak, grad_trace = _reverse(trace, positive)
        value_errors = int(np.count_nonzero(current != expected))
        winner_errors = int(np.count_nonzero(used_winner != winners))
        metrics = {
            "value_errors": value_errors,
            "winner_errors": winner_errors,
            "traced_winner_errors": int(np.count_nonzero(trace != winners)),
            "grad_errors": int(np.count_nonzero(grad != grad0)),
            "traced_grad_errors": int(np.count_nonzero(grad_trace != grad0)),
            "grad_relative_l2": _relative_l2(grad, grad0),
            "traced_grad_relative_l2": _relative_l2(grad_trace, grad0),
            "backward_peak": route_peak, "traced_backward_peak": trace_peak,
            "peak_slots": peak_slots, "saved_rows": int(np.count_nonzero(last >= 0)),
            "saved_reads": saved_reads, "updated_reads": updated_reads,
            "fresh_reads": fresh_reads,
            "updated_tag_reads": updated_reads * channels if mode == "tagged" else 0,
            "snapshot_peak_bytes_f32_i32": 4 * channels * peak_slots,
            "output_tape_bytes_i32": 4 * orig_elems,
            "training_peak_bytes_f32_i32": 8 * orig_elems + 4 * channels * peak_slots,
        }
        if upstream is not None:
            actual = _reverse(used_winner, upstream)[1]
            actual_trace = _reverse(trace, upstream)[1]
            metrics["actual_grad_relative_l2"] = _relative_l2(actual, actual0)
            metrics["traced_actual_grad_relative_l2"] = _relative_l2(actual_trace, actual0)
            if details:
                metrics["actual_gradient"] = actual.tolist()
                metrics["traced_actual_gradient"] = actual_trace.tolist()
        if details:
            metrics.update(values=current.tolist(), winners=used_winner.tolist(),
                           traced_winners=trace.tolist(), gradient=grad.tolist(),
                           traced_gradient=grad_trace.tolist(), slot_profile=profile)
        modes[mode] = metrics
    return {"n": n, "channels": channels, "cells": orig_elems, "sync_peak": peak,
            "sync_ref_edits": ref_edits, "oracle": oracle, "modes": modes}

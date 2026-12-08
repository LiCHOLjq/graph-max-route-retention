"""Benchmark four exact layer implementations and compare each native output with NumPy."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile

import numpy as np
from workloads import iter_workloads


HERE = Path(__file__).resolve().parent
MODES = ("sync", "original_only", "physical", "tagged")
I32 = np.int32
F32 = np.float32


def sha256(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def compiler(tmp):
    cxx = os.environ.get("CXX", "g++")
    dll = tmp / ("joint.dll" if os.name == "nt" else "joint.so")
    flags = ["-O3", "-std=c++17", "-DNDEBUG", "-shared", "-fPIC"]
    subprocess.run([cxx, *flags, str(HERE/"native.cpp"), "-o", str(dll)], check=True)
    lib = ctypes.CDLL(str(dll))
    kernel = lib.replay
    ip = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    fp = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    lp = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    kernel.argtypes = [ctypes.c_int32]*3 + [ip]*6 + [fp]*3 + [ip, fp, fp, lp]
    kernel.restype = None
    return kernel, {
        "compiler":subprocess.check_output([cxx,"--version"],text=True).splitlines()[0],
        "flags":flags, "cpp_sha256":hashlib.sha256((HERE/"native.cpp").read_bytes()).hexdigest(),
        "binary_sha256":hashlib.sha256(dll.read_bytes()).hexdigest(),
    }


def expected_output(closed, x, priority, upstream):
    """Evaluate sums of input gradients in ascending receiver order, as native scatter."""
    n, channels = x.shape
    ranks = np.argsort(priority)
    values = np.empty_like(x)
    winners = np.empty(x.shape, dtype=I32)
    for v, neighbors in enumerate(closed):
        indices = np.array(sorted(neighbors), dtype=I32)
        gathered = x[indices]
        values[v] = gathered.max(axis=0)
        ranks_at_max = np.where(gathered == values[v], ranks[indices,None], n)
        winners[v] = indices[ranks_at_max.argmin(axis=0)]
    gradient = np.zeros_like(x)
    np.add.at(gradient, (winners, np.arange(channels)), upstream)
    return values, winners, gradient


def prepare(closed, sorted_rows, execution, rank, mode):
    """Compile source/slot addresses; simulate release before save at each step."""
    n = len(closed)
    if mode == "sync":
        return np.empty(0, I32), np.empty(0, I32), 0, 0, 0
    times = np.argsort(execution)
    last = [-1] * n
    need = [[] for _ in range(n)]
    live = [[] for _ in range(n)]
    locally_last = [all(rank[w] <= rank[u] for w in closed[u]) for u in range(n)]
    for at, v in enumerate(execution):
        for j, u in enumerate(sorted_rows[v]):
            if times[u] >= at:
                continue
            use_updated = mode != "original_only" and closed[u] <= closed[v]
            if mode == "physical":
                use_updated = use_updated and locally_last[u]
            if use_updated:
                live[v].append(j)
            else:
                need[v].append(j)
                last[u] = at
    ends = [[] for _ in range(n)]
    for u, t in enumerate(last):
        if t >= 0:
            ends[t].append(u)
    save_at = np.full(n, -1, I32)
    slot_of = {}
    free = []
    peak = 0
    plan = [list(row) for row in sorted_rows]
    for t, v in enumerate(execution):
        for j in need[v]:
            u = sorted_rows[v][j]
            plan[v][j] = n + slot_of[u]
        if mode == "tagged":
            for j in live[v]:
                plan[v][j] = -1 - sorted_rows[v][j]
        for u in ends[t]:
            free.append(slot_of.pop(u))
        if last[v] >= 0:
            if not free:
                free.append(peak)
                peak += 1
            slot_of[v] = free.pop()
            save_at[v] = slot_of[v]
    assert not slot_of and len(free) == peak
    return (np.asarray([a for row in plan for a in row],dtype=I32), save_at,
            peak, sum(t>=0 for t in last), sum(map(len,live)))


def benchmark(w, exec_key, priority_key, kernel):
    x = np.ascontiguousarray(w["X"], dtype=F32)
    n, channels = x.shape
    if not np.isfinite(x).all():
        raise ValueError("Native kernel requires finite features")
    supplied = w["upstream"]
    upstream = np.broadcast_to(np.arange(1,n+1)[:,None], x.shape) if supplied is None else supplied
    upstream = np.ascontiguousarray(upstream, dtype=F32)
    closed = w["closed"]
    execution = np.asarray(w["orders"][exec_key], dtype=I32)
    priority = np.asarray(w["orders"][priority_key], dtype=I32)
    rank = np.argsort(priority).astype(I32)
    rows = [sorted(row, key=rank.__getitem__) for row in closed]
    ptr = np.cumsum([0]+[len(row) for row in rows], dtype=I32)
    idx = np.asarray([v for row in rows for v in row], dtype=I32)
    expected, winner0, grad0 = expected_output(closed,x,priority,upstream)
    tape = np.empty(x.shape,dtype=I32)
    grad = np.empty_like(x)
    ns = np.empty(2,dtype=np.int64)
    resources = {}
    modes = {}

    for mode in MODES:
        read_at, save_at, peak, distinct, live = prepare(closed,rows,execution,rank,mode)
        data = np.empty((n+peak,channels),dtype=F32)
        out = np.empty_like(x) if mode=="sync" else np.empty(0,F32)
        scratch = np.empty(0,F32) if mode=="sync" else np.empty(channels,F32)
        # The same checker's rank array is passed to all calls; the C++
        # direct/sync specializations compile out rank access completely.
        buffers = {
            "value_rows":x.nbytes, "snapshot_rows":peak*channels*4,
            "distinct_output_values":out.nbytes, "winner_tape":tape.nbytes,
            "scratch_value_row":scratch.nbytes,
            "common_csr_row_ptr":ptr.nbytes, "common_csr_columns":idx.nbytes,
            "execution_order":execution.nbytes, "read_plan":read_at.nbytes,
            "save_plan":save_at.nbytes, "priority_rank":rank.nbytes if mode=="tagged" else 0,
            "backward_input_gradient":upstream.nbytes, "backward_output_gradient":grad.nbytes,
        }
        buffers["forward_value_tape_snapshot_scratch"] = data.nbytes + out.nbytes + tape.nbytes + scratch.nbytes
        buffers["schedule_excluding_csr"] = (execution.nbytes + read_at.nbytes +
                                            save_at.nbytes + buffers["priority_rank"])
        resources[mode] = read_at, save_at, data, out, scratch
        modes[mode] = {"peak_slots":peak, "saved_rows":distinct, "updated_reads":live,
                       "updated_tag_reads":live*channels if mode=="tagged" else 0,
                       "buffers_bytes":buffers, "blocks":[]}

    def once(mode):
        read_at,save_at,data,out,scratch = resources[mode]
        data[:n] = x
        grad.fill(0)
        kernel(MODES.index(mode),n,channels,ptr,idx,execution,rank,read_at,save_at,
               data,out,scratch,tape,upstream,grad,ns)
        observed = out if mode=="sync" else data[:n]
        if not (np.array_equal(observed,expected) and np.array_equal(tape,winner0)
                and np.array_equal(grad,grad0)):
            raise AssertionError((w["name"],mode,exec_key,priority_key,
                                  np.count_nonzero(observed!=expected),
                                  np.count_nonzero(tape!=winner0),np.count_nonzero(grad!=grad0)))
        return int(ns[0]), int(ns[1])

    for mode in MODES:
        once(mode)
    for block in range(7):
        order = list(MODES)
        if block >= 4:
            order.reverse()
        offset = block % 4
        for position, mode in enumerate(order[offset:] + order[:offset]):
            fwd,bwd = once(mode)
            modes[mode]["blocks"].append({"block":block+1, "run_position":position+1,
                                         "forward_ns":fwd,"backward_ns":bwd,"total_ns":fwd+bwd})
    for record in modes.values():
        for metric in ("forward_ns","backward_ns","total_ns"):
            record["median_"+metric] = statistics.median(b[metric] for b in record["blocks"])
        record["verification"] = {"warmup_and_blocks":8,"exact_values":True,"exact_winners":True,
                                  "exact_input_gradient":True}
    return {"name":w["name"],"graph":w["graph"],"feature_mode":w["mode"],
            "execution":exec_key,"priority":priority_key,"n":n,"channels":channels,
            "csr_entries":int(ptr[-1]), "upstream":"r+1" if supplied is None else "frozen loss cast float32",
            "expected_sha256":{"values":sha256(expected),"winners":sha256(winner0),"gradient":sha256(grad0)},
            "modes":modes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="joint-cpu-") as td:
        kernel,meta = compiler(Path(td))
        meta.update(platform=platform.platform(),machine=platform.machine(),processor=platform.processor(),
                    python=sys.version.split()[0],numpy=np.__version__,
                    affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None)
        cases=[]
        for w in iter_workloads():
            if w["family"]!="jq26_full" or w["mode"] not in ("bit1","trained64"):
                continue
            for exec_key,priority_key in (("id","id"),("rcm","minimax")):
                cases.append(benchmark(w,exec_key,priority_key,kernel))
                print(w["name"],exec_key,priority_key,flush=True)
    if len(cases)!=10:
        raise ValueError("Expected five full inputs and two schedules")
    if sys.platform.startswith("linux"):
        import resource
        meta["maxrss_kib_whole_python_process"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    receipt = {"environment":meta,"units":"nanoseconds",
               "method":"Single-threaded C++17, one warm-up per kernel and seven rotated blocks. Row priority is compiled into the identical CSR ordering. Sync uses a separate output buffer; in-place reads are precompiled to physical slots that are reused after final reads. Source IDs for updated rows in tagged mode use the final output winner tape. No answer is preloaded. Tape initialization occurs implicitly during reduction. The timers include forward max, copy-to-slot/writeback, and backward scatter. Outside timing: plan build, allocation, input reset, gradient zeroing, oracle, and per-run verification. Memory is native per-policy live buffer capacity including slot pool; Python allocator, verifier, coallocated benchmark modes, allocator padding and graph generation are excluded from these counts. maxrss_kib, if present, describes the whole Python process alone.",
               "cases":cases}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()

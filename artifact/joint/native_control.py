"""Frozen Cora, fixed RCM, two priorities, five correct CPU kernels.

Example: taskset -c 2 python -B native_control.py --out results/native_control.json
The output is created exclusively. The four reference kernels are compiled
from the archived C++ source alongside the self-winner predicate kernel.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile

import numpy as np

from native_bench import I32, F32, MODES, expected_output, prepare, sha256
from workloads import iter_workloads


ROOT = Path(__file__).resolve().parent
NAMES = (*MODES, "self_winner")


def run_case(w, priority_name, kernel, blocks):
    x = np.ascontiguousarray(w["X"], dtype=F32)
    n, channels = x.shape
    upstream = np.ascontiguousarray(w["upstream"], dtype=F32)
    execution = np.asarray(w["orders"]["rcm"], dtype=I32)
    priority = w["orders"][priority_name]
    rank = np.argsort(priority).astype(I32)
    closed = w["closed"]
    rows = [sorted(group, key=rank.__getitem__) for group in closed]
    ptr = np.cumsum([0]+[len(group) for group in rows], dtype=I32)
    idx = np.concatenate(rows).astype(I32)
    expected = expected_output(closed, x, priority, upstream)
    tape = np.empty(x.shape, dtype=I32)
    grad = np.empty_like(x)
    ns = np.zeros(2, dtype=np.int64)
    output, resources = {}, {}
    for name in NAMES:
        plan_mode = "tagged" if name == "self_winner" else name
        reads, saves, peak, saved, live = prepare(closed, rows, execution, rank, plan_mode)
        data = np.empty((n + peak, channels), dtype=F32)
        out = np.empty_like(x) if name == "sync" else np.empty(0, dtype=F32)
        scratch = np.empty(0 if name == "sync" else channels, dtype=F32)
        resources[name] = (reads, saves, data, out, scratch)
        sizes = dict(values=data.nbytes, output=out.nbytes, tape=tape.nbytes,
                     scratch=scratch.nbytes, ptr=ptr.nbytes, idx=idx.nbytes,
                     execution=execution.nbytes, read_plan=reads.nbytes,
                     save_plan=saves.nbytes, rank=rank.nbytes if name == "tagged" else 0)
        output[name] = dict(peak_slots=peak, distinct_saved=saved, updated_row_reads=live,
                            updated_id_reads=live*channels if name in ("tagged","self_winner") else 0,
                            buffer_bytes=sizes, forward_bytes=sum(sizes.values()),
                            with_gradients_bytes=sum(sizes.values())+grad.nbytes+upstream.nbytes,
                            blocks=[])

    def once(name):
        reads, saves, data, out, scratch = resources[name]
        data[:n] = x
        grad.fill(0)
        kernel(NAMES.index(name),n,channels,ptr,idx,execution,rank,reads,saves,
               data,out,scratch,tape,upstream,grad,ns)
        observed = (out if name == "sync" else data[:n], tape, grad)
        if not all(np.array_equal(a,b) for a,b in zip(observed,expected)):
            raise ValueError(f"Synchronous check failed for {name}/{priority_name}")
        return tuple(map(int, ns))

    for mode in NAMES:
        once(mode)
    for block in range(blocks):
        # Five rotations per direction balance every mode across run positions.
        order = list(NAMES if (block//5)%2 == 0 else reversed(NAMES))
        offset = block % 5
        for position, mode in enumerate(order[offset:] + order[:offset], 1):
            forward, backward = once(mode)
            output[mode]["blocks"].append(dict(block=block+1, run_position=position,
                forward_ns=forward, backward_ns=backward, total_ns=forward+backward))
    for mode in output.values():
        mode["median_total_ns"] = statistics.median(b["total_ns"] for b in mode["blocks"])
    return dict(execution="rcm", priority=priority_name, n=n, channels=channels,
                verified_calls=(1+blocks)*len(NAMES), oracle_sha256=[sha256(a) for a in expected],
                modes=output)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--blocks", type=int, default=20)
    args = ap.parse_args()
    if args.blocks <= 0 or args.blocks % 10:
        ap.error("Use a positive multiple of ten paired blocks for balanced placement.")
    w = next(w for w in iter_workloads() if w["mode"] == "trained64")
    cxx = os.environ.get("CXX","g++")
    flags = ["-O3","-std=c++17","-DNDEBUG","-shared","-fPIC"]
    with tempfile.TemporaryDirectory() as td:
        libpath = Path(td)/("control.dll" if os.name=="nt" else "control.so")
        subprocess.run([cxx,*flags,str(ROOT/"native_control.cpp"),"-o",str(libpath)],check=True)
        lib = ctypes.CDLL(str(libpath))
        kernel = lib.replay
        i, f, t = [np.ctypeslib.ndpointer(dtype=dt,flags="C_CONTIGUOUS") for dt in (I32,F32,np.int64)]
        kernel.argtypes = [ctypes.c_int32]*3+[i]*6+[f]*3+[i,f,f,t]
        kernel.restype = None
        cases = [run_case(w,p,kernel,args.blocks) for p in ("id","minimax")]
        dll_sha = hashlib.sha256(libpath.read_bytes()).hexdigest()
        # Release the DLL before temporary-directory cleanup on Windows.
        if os.name == "nt":
            import _ctypes
            _ctypes.FreeLibrary(lib._handle)
    paths = ("native.cpp","native_control.cpp","native_bench.py","native_control.py")
    env = dict(compiler=subprocess.check_output([cxx,"--version"],text=True).splitlines()[0],
               flags=flags, platform=platform.platform(), numpy=np.__version__,
               affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
               source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
               binary_sha256=dll_sha)
    report = dict(environment=env, workload=w["name"], cases=cases,
        method="One warmup per mode followed by rotated blocks in alternating directions. Forward and scatter timers exclude preprocessing, allocation and resets. Compared values, winners and float32 input gradients to independent synchronous oracle after every call. Buffer bytes are capacities of arrays required by each policy.")
    with args.out.open("x", encoding="utf8") as out:
        json.dump(report,out,indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()

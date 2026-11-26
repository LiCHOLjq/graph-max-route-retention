#!/usr/bin/env bash
# Run on a Linux CPU host with Python, NumPy, SciPy, g++ and OpenMP.
set -euo pipefail
source_dir="$(cd "$(dirname "$0")" && pwd)"
run_dir="$(mktemp -d "${TMPDIR:-/tmp}/pool-order.XXXXXXXX")"
python_bin="$(command -v "${PYTHON:-python3}")"
cp "$source_dir"/*.py "$source_dir/backward.cpp" "$run_dir/"
cp -r "$source_dir/inputs" "$run_dir/inputs"
cd "$run_dir"
mkdir results
echo "Reproduction directory: $run_dir"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"$python_bin" verify.py --out results/oracle_checks.json
"$python_bin" experiment.py cora citeseer cornell
"$python_bin" time_backward.py --results results
"$python_bin" retention_bound.py
"$python_bin" exact_edits.py
"$python_bin" hardness_check.py --out results/hardness.json
for graph in cora citeseer cornell texas; do
    "$python_bin" retention_study.py "$graph"
    "$python_bin" exact_study.py "$graph" --seconds 15
    "$python_bin" sensitivity.py "$graph"
done
"$python_bin" audit_release.py

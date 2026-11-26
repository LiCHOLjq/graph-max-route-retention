#!/usr/bin/env bash
# Reconstruct supplemental Cora solver records in a new directory on Linux.
set -eu
cd "$(dirname "$0")"
python_bin="$(command -v "${PYTHON:-python3}")"
out="$(mktemp -d "${TMPDIR:-/tmp}/cora-extended.XXXXXXXX")"
printf 'Additional Cora records: %s\n' "$out"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"${CXX:-g++}" -O3 -std=c++17 cora_repair.cpp -o "$out/cora_repair"
run_case() {
    local mode="$1" cap="$2" cpu="$3"
    taskset -c "$cpu" "$python_bin" cora_extended.py "$mode" "$cap" --seconds 160 --out "$out"
    taskset -c "$cpu" "$python_bin" cora_repair_run.py "$mode" "$cap" --seconds 90 --out "$out" --binary "$out/cora_repair"
    if [ "$mode" = bit1 ]; then
        taskset -c "$cpu" "$python_bin" cora_pair_bound.py "$cap" --seconds 120 --out "$out"
    fi
}
# Set these to four physical cores allowed by the local cpuset.
read -r -a cpus <<< "${CORA_CPUS:-8 9 10 11}"
if [ "${#cpus[@]}" != 4 ]; then echo "CORA_CPUS must specify four CPU IDs" >&2; exit 2; fi
run_case bit1 86 "${cpus[0]}" & first=$!
run_case bit1 127 "${cpus[1]}" & second=$!
run_case bit2 86 "${cpus[2]}" & third=$!
run_case raw16 53 "${cpus[3]}" & fourth=$!
wait "$first"
wait "$second"
wait "$third"
wait "$fourth"
"$python_bin" audit_cora_extended.py --dir "$out"

# Additional computation on Cora

Each row uses the previously frozen Cora graph, feature tensor, canonical source order, and peak cap. The four instances were selected after the initial and clean computations left gaps. All timings below describe supplemental solvers on the designated CPU server. Each instance used one physical core (8, 9, 10, and 11 in table order), NumPy 2.5.5, SciPy 1.18.1, and single-threaded BLAS.

| Features | Peak cap | Prior interval | 160-second solver budget | 90-second local search cost | Final interval |
|---|---:|---:|---:|---:|---:|
| One bit | 86 | 242–390 | 295–390 | 359 | 300–359 |
| One bit | 127 | 90–131 | 106–131 | 129 | 110–129 |
| Two bits | 86 | 186–263 | 188 | 254 | 188 |
| Raw 16 | 53 | 2,014–2,036 | 2,014 | 2,034 | 2,014 |

The 160-second column combines the longer cycle-cut solver's numerical lower bound and feasible order with the previously archived bounds and orders. The two-bit solver stopped after 44.5 seconds and the raw-feature solver after 22.6 seconds, both with matching bounds. The separate local search always starts from the original archived order. A lower edit count from another run takes precedence. It proposes insertion and swap moves, accepts penalized overload while searching, and saves only feasible incumbents. A final 120-second solve on each one-bit instance adds explicit pair-order implications and a feasible objective cutoff. It strengthened the two lower bounds to 300 and 110. Its records use the prefix `pairs_`.

The replay script `reproduce_cora_extended.sh` in the artifact root compiles the C++17 local search and reruns all three stages, recording output in a new temporary directory. It uses `python3` by default. Set `PYTHON` for a specific NumPy/SciPy environment and `CORA_CPUS` to four distinct physical CPU IDs if the default set is unavailable. Wall-clock limits can change the number of search iterations and the final bounds.

From the artifact root, run `python audit_cora_extended.py` to regenerate `summary.json` from the shipped records. It sorts real neighbors by each saved priority, computes maxima from the frozen features, checks every reported upper bound and cap, and selects the smallest verified edit count and largest reported lower bound for each case. The ten priority witnesses are stored in the NPZ files. Lower bounds above the separately checked relaxations rely on numerical mixed-integer solver duals. The audit independently verifies feasible costs and their bookkeeping.

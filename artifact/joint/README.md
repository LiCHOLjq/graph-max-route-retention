# Reproducing winner-preserving in-place graph max aggregation

The merged study uses **closed** neighborhoods. Its 77 graph/feature inputs comprise 13 full-graph settings and 64 induced panels. Each of the 334 schedule/priority pairs has its own synchronous reference. The preceding open-neighborhood study and its trained Cora checkpoint are in the parent artifact directory. The code locates these resources relative to its files, so the checkout can have any name.

## Restore the inputs

Run the shell examples from `artifact/joint/` in a checkout containing the parent artifact. Input generation requires NumPy and SciPy. The original CPU run used Python 3.12.3, NumPy 2.5.5 and GCC 13.3.0. The original solver environment used SciPy 1.18.1. Set single-threaded BLAS and leave Python assertions enabled. The following creates a uniquely named directory for new results. The remaining examples use the same shell and `$RUN`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN=$(mktemp -d "$PWD/rerun.XXXXXXXX")
printf '%s\n' "$RUN"
python -B fetch_sources.py
```

In a fresh checkout, build the frozen inputs. With an existing `inputs/` directory, start at `--verify`. The builder validates a staging directory before installing it.

```sh
python -B workloads.py --build
python -B workloads.py --verify
python -B verify_panel_sources.py
```

The fetcher verifies and reuses the six citation/WebKB files. It also obtains the two Harwell–Boeing Matrix Market files and both SNAP graphs for the panels. For offline preparation place the ten files at the listed locations relative to `artifact/` and run `python -B fetch_sources.py --verify-only`. Input verification uses exact digests for the panel JSON and all frozen arrays except the two floating-point outputs described under M5 below. [Data locations and publisher hashes](sources.json) · [Expected input digests](expected_inputs.json)

Panel roots depend deterministically on the source filename and source vertex identifiers. The panel selection expands a connected set to 18 vertices, with SHA-256 tie breaking. The verifier reconstructs all 64 original-ID mappings directly from the four source graphs, checks their induced edges, recomputes optimal and RCM orders and excludes the next lower slot budget. The 64 optimal peaks sum to 146. The archived indices, roots and orders are in [panel_witnesses.json](panel_source/panel_witnesses.json). The generation and checking code originates in the value-only R2 study. [Original selection](panel_source/alpha/study.py) · [Reusable-slot algorithm](panel_source/revision/panels/analyze.py)

## Check the recorded evidence

```sh
python -B audit_results.py
python -B verify_frontiers.py --small results/small_exact.json --all results/allpriority64.json --out "$RUN/frontier_audit.json"
python -B verify_traced_sources.py
```

The first check cross-references the semantic replay, native buffer inventory, true-loss gradient results and reported frontiers. The second compares the exact search against factorial enumeration on 120 small cases and replays 223 witnesses on the panels. Completeness on the 18-vertex panels relies on the exact search. The trained-source check concerns one frozen Cora checkpoint. In the two affected traced replays, each had 18 positive-maximal winner substitutions, including 13 with nonzero upstream derivatives. The two substituted sources have identical input features. [Gradient results](results/trained_vjp.json) · [Source-pair audit](results/traced_sources_audit.json)

## Repeat the experiments

Use a new output directory. The Linux native benchmark needs a C++17 compiler and one allowed processor. Replace the CPU number below with an available one. It recompiles the kernel and validates each timed run. The original design used one warm-up plus seven measured blocks. Elapsed times and process memory readings depend on the system.

```sh
mkdir "$RUN/original"
python -B run_joint.py --out "$RUN/original/replays.jsonl"
python -B small_exact.py --out "$RUN/original/small_exact.json"
python -B panel_frontier.py --out "$RUN/original/panel_frontier.json"
python -B allpriority_anchor.py --all-panels --workers 4 --seconds 180 --out "$RUN/original/allpriority64.json"
python -B verify_frontiers.py --small "$RUN/original/small_exact.json" --all "$RUN/original/allpriority64.json" --out "$RUN/original/frontier_audit.json"
python -B trained_vjp.py --out "$RUN/original/trained_vjp.json"
taskset -c 2 python -B native_bench.py --out "$RUN/original/cpu.json"
python -B audit_results.py --results "$RUN/original"
```

If the panel search reports unresolved cases on a slower host, increase its per-panel time limit. The recorded all-panel run finished all 64. Input hashes, discrete routing results and feasible witnesses can be compared exactly. Float-valued norms can vary in their final bits across BLAS implementations.

## Controls added after the original experiment

### M1 · Winner retention at a common write peak

```sh
python -B review_controls.py priority --out "$RUN/priority_controls.json"
```

This compares ID priority, the archived minimum-peak order and the smallest-feasible-ID order at fixed RCM execution on nine closed-neighborhood inputs. These comprise the one- and two-bit features on four full graphs and the trained Cora activation. The latter two orders must attain the same certified minimum write peak. The report stores the permutations for the smallest-feasible-ID rule, each method's edit count against synchronous ID winners, and the slots for three read policies. On the seven-channel Cora one-bit input the two orders attain peak 74 with 10,775 and 414 edits respectively. The rule supplies a feasible edit count. [Recorded priorities and counts](results/priority_controls.json)

### M2 · Native timing and paired block differences

To **analyze the recorded timings**, run the following command. It reads the seven-block campaign in `results/cpu.json` and the twenty-block campaign in `results/native_control.json`. It pairs equal block IDs within one setting and campaign, subtracts baseline time from method time, and reports all differences in nanoseconds and their linearly interpolated quartiles. Ratios use the two marginal medians. The first byte count covers the forward arrays and plans. The second includes both gradient tensors. [Raw original timing](results/cpu.json) · [Raw five-kernel timing](results/native_control.json) · [Paired differences](results/paired_native.json)

```sh
python -B review_controls.py paired --out "$RUN/paired_archived.json"
```

For the frozen Cora RCM/ID setting, the recorded tagged implementation saved 176 forward bytes relative to direct rows. Its median paired time difference was +404,401 ns over 20 blocks. For RCM/minimum-peak priority the corresponding saving was 29,872 bytes and the median paired difference was +281,602.5 ns. These capacity figures include policy-specific plans and the explicit rank table charged to tagging. [Paired totals and per-block differences](results/paired_native.json)

To **collect new timings**, choose one allowed logical CPU on Linux. The original benchmark runs four kernels on ten settings. The second benchmark holds RCM execution fixed on frozen 64-channel Cora and evaluates ID and minimum-peak priorities. Each setting gets one warm-up per kernel and 20 measured blocks across five kernels, including the self-winner predicate from M4. Each call checks the values, winners and scattered FP32 gradient. The measured interval includes forward reduction and backward scatter. Plan construction, allocation, resets and oracle checks occur outside the timers. The two campaigns can also be run separately. To pair new results, keep the two filenames in one new directory and use `--timings-dir`. The paired reader expects seven and twenty blocks respectively.

```sh
CPU=2
mkdir "$RUN/timing"
taskset -c "$CPU" python -B native_bench.py --out "$RUN/timing/cpu.json"
taskset -c "$CPU" python -B native_control.py --blocks 20 --out "$RUN/timing/native_control.json"
python -B review_controls.py paired --timings-dir "$RUN/timing" --out "$RUN/paired_new.json"
```

### M3 · Panel-boundary sensitivity and exact-search cost

```sh
python -B boundary_audit.py --verify results/boundary_v012.json
python -B boundary_small_check.py --out "$RUN/boundary_small.json"
```

The first command replays every witness from both 18-vertex searches and checks the original induced-panel result against its archive. The second compares complete frontiers with full permutation enumeration on all nine connected unlabeled two- through four-vertex graphs. Each graph receives every possible neighborhood for one external vertex and four feature assignments, giving 464 cases. [Per-panel results and measurements](results/boundary_v012.json) · [Factorial check](results/boundary_small.json)

To repeat both exact searches, select allowed logical CPUs on distinct physical cores. A single CPU is also supported. Each panel/rule combination runs in a fresh single-threaded process. Both rules use the same CPU for a given panel. The report records each solve's wall time and the Linux process's peak resident set size in KiB through the solve. The latter includes Python and NumPy.

```sh
python -B boundary_audit.py --cpus 10,11 --seconds 300 --out "$RUN/boundary.json"
python -B boundary_audit.py --verify "$RUN/boundary.json"
```

The restricted rule allows an updated-row read only when the donor's neighborhood is also contained in the reader's neighborhood in the source graph. Reduction inputs, priorities and backward objectives stay on the panel. The original rule produced 223 frontier witnesses and the restricted rule 207. Requiring the two backward objectives increased the direct-row minimum on nine versus three panels. Replay checks witness feasibility. The all-priority search establishes frontier completeness. Its implementation accepts 2–18 vertices, fewer than 125 receiver/channel cells and up to 16,384 eligible independent sets. The soft time limit is checked between searches. [Exact solver](allpriority_anchor.py) · [Boundary audit](boundary_audit.py)

### M4 · Returning a physical row with a self-winner predicate

```sh
python -B review_controls.py mask --out "$RUN/masked_replays.json"
```

An overwritten, inclusion-safe candidate can participate in a channel only if its stored original winner equals the candidate's own row ID. Fresh and saved originals participate directly. The program checks forward values, winning physical rows, scattered gradients and slot occupancy for all 334 configurations. For the frozen Cora layer it also checks the upstream gradient of the classification loss. The native implementation in the M2 benchmark consults the stored winner ID to form this predicate. Reporting a Boolean predicate describes the information needed for this comparison. Its storage and timings are those of the implemented winner-tape lookup. [Predicate replay](results/masked_replays.json) · [Native implementation](native_control.cpp)

### M5 · Portable frozen inputs and independent loss-gradient audit

```sh
python -B workloads.py --verify
python -B audit_results.py --results results --inputs inputs
python -B test_numeric_audit.py --inputs inputs --report results/trained_vjp.json
```

The default build and verification require exact array digests for topology, feature tensors including trained activations, orders, labels, training inputs and model ingredients. For `cora.npz` fields `training_loss` and `upstream`, the verifier independently computes a binary64 cross-entropy reference from the hash-checked ingredients. It checks shape, dtype, finiteness and upstream nonzero support, then requires absolute loss error at most `1e-7`, relative upstream L2 error at most `2e-6` and a componentwise comparison with `atol=3e-10` and `rtol=3e-6`. To require the archived bit patterns for these two arrays as well, use `python -B workloads.py --verify --strict`, or add `--strict` to `--build` in a fresh checkout. A portable rebuild can pass the numerical checks while differing at the bit level. [Verifier and reference calculation](workloads.py) · [Expected digests](expected_inputs.json)

A [recorded portability check](results/numeric_portability.json) used single-threaded NumPy 2.4.0 and OpenBLAS 0.3.30 on Windows. Its default Haswell dispatch reproduced all 104 digests. With `OPENBLAS_CORETYPE=Sandybridge` in the environment before launching Python, the build passed in portable mode and failed as expected in strict mode for the FP32 upstream tensor only. The two dispatches differed by at most 1.46e-10 per component. CPU dispatch overrides are specific to compatible processors and BLAS builds.

The results audit calls `projection_audit.py` to recompute three derivative error ratios for all six frozen-Cora order pairs from the synchronous and competing winners. The projection uses the sparse input features and the pre-ReLU gradient. The tagged errors must be exactly zero. The perturbation test changes the upstream tensor, loss, a discrete feature and a reported projection-gradient error in temporary data, and verifies that each alteration is rejected. [Independent gradient audit](projection_audit.py) · [Perturbation test](test_numeric_audit.py) · [Reference VJP measurements](results/trained_vjp.json)

### Closed-neighborhood hardness construction

```sh
python -B ../single_channel_check.py --closed --out "$RUN/single_channel_closed.json"
python -B ../single_channel_check.py --out "$RUN/single_channel_open.json"
```

The first command checks the one-channel, fixed-cap-six reduction with the receiver included. Four private zero leaves per marker implement the closed-neighborhood gadget. The checker covers all 74 labeled simple base graphs on two to four vertices and replays all 597 constructive covers. It enumerates the 144 active orders across the two two-vertex cases. The second command reproduces the earlier open-neighborhood construction. [Closed-neighborhood results](../results/single_channel_closed.json) · [Open-neighborhood results](../results/single_channel_check.json)

## Storage-only supporting experiments

The primary panel and whole-graph evidence comes from the earlier static, value-only read policy. To reproduce the separate four-graph holdout, add the sources listed in [holdout_sources.json](holdout_sources.json). The four are additional to the ten used by the joint experiment.

```sh
python -B fetch_sources.py --include-holdout
python -B panel_source/alpha/check.py
python -B panel_source/revision/panels/analyze.py --verify
python -B panel_source/holdout/verify.py
python -B panel_source/revision/solver/verify_record.py
```

The holdout verifier checks the integer certificates for USAir97 and Gnutella06 and replays the archived schedules. For DWT1005 and email-Eu-core the stronger lower bounds rely on the recorded numerical MILP duals. The solver verifier compares the final native reports with the JSON and checks primal covers. The two logs retain the native output with the workstation directory removed from the initial warning. Their local checksums reflect that edit. The source-specific matching and cover witnesses record derived vertex identifiers. An optional independent solve uses `panel_source/revision/solver/rerun.py --output NEW_DIRECTORY` with NumPy, SciPy, NetworkX and psutil.

## Public file selection

[PUBLIC_SHA256SUMS](PUBLIC_SHA256SUMS) enumerates the public additions under this directory. Distribute those paths and the checksum file itself. They comprise author-written code, protocols, checksums, generated measurements and witnesses. The existing public artifact supplies the checkpoint and upstream model code.

Use the publisher downloads to provision all raw inputs. The local `inputs/` directory includes graph topology, original IDs, labels and a sparse matrix from which Cora's word indicators can be reconstructed. The `panel_source/alpha/inputs/` and `panel_source/holdout/inputs/` directories also contain publisher data. All three directories are omitted from the public list. The study's source identifiers, measurement tables and schedules provide provenance and verification. Rights to the underlying datasets remain with their respective providers.

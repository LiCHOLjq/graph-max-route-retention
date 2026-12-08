# Reproducing winner-preserving in-place graph max aggregation

The merged study uses **closed** neighborhoods. Its 77 graph/feature inputs comprise 13 full-graph settings and 64 induced panels. Each of the 334 schedule/priority pairs has its own synchronous reference. The preceding open-neighborhood study and its trained Cora checkpoint are in the parent artifact directory. The code locates these resources relative to its files, so the checkout can have any name.

## Restore the inputs

From the repository root enter `artifact/joint/`. Input generation requires NumPy and SciPy. The original CPU run used Python 3.12.3, NumPy 2.5.5 and GCC 13.3.0. The original solver environment used SciPy 1.18.1. Set single-threaded BLAS for input generation. Leave Python assertions enabled.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B fetch_sources.py
python -B workloads.py --build
python -B workloads.py --verify
python -B verify_panel_sources.py
```

The fetcher verifies and reuses the six original citation/WebKB files. It also obtains the two Harwell–Boeing Matrix Market files and both SNAP graphs for the panels. Filenames, official download URLs and SHA-256 hashes are in [sources.json](sources.json). For offline preparation place the ten files at the listed locations relative to `artifact/` and run `fetch_sources.py --verify-only`. In a local copy already containing `joint/inputs/`, use `--verify` directly. A fresh build checks each frozen array's shape, dtype and values against the independent digests in [expected_inputs.json](expected_inputs.json). This includes the trained activations and upstream derivatives. The panel JSON also has a fixed byte digest.

Panel roots depend deterministically on the source filename and source vertex identifiers. The panel selection expands a connected set to 18 vertices, with SHA-256 tie breaking. The verifier reconstructs all 64 original-ID mappings directly from the four source graphs, checks their induced edges, recomputes optimal and RCM orders and excludes the next lower slot budget. The 64 optimal peaks sum to 146. The archived indices, roots and orders are in [panel_witnesses.json](panel_source/panel_witnesses.json). The generation and checking code originates in the value-only R2 study. [Original selection](panel_source/alpha/study.py) · [Reusable-slot algorithm](panel_source/revision/panels/analyze.py)

## Check the recorded evidence

```sh
mkdir -p rerun
python -B audit_results.py
python -B verify_frontiers.py --small results/small_exact.json --all results/allpriority64.json --out rerun/frontier_audit.json
python -B verify_traced_sources.py
```

The first check cross-references the semantic replay, native buffer inventory, true-loss gradient results and reported frontiers. The second compares the exact search against factorial enumeration on 120 small cases and replays 223 witnesses on the panels. Completeness on the 18-vertex panels relies on the exact search. The trained-source check concerns one frozen Cora checkpoint. In the two affected traced replays, each had 18 positive-maximal winner substitutions, including 13 with nonzero upstream derivatives. The two substituted sources have identical input features. [Gradient results](results/trained_vjp.json) · [Source-pair audit](results/traced_sources_audit.json)

## Repeat the experiments

Use a new output directory. The Linux native benchmark needs a C++17 compiler and one allowed processor. Replace the CPU number below with an available one. It recompiles the kernel and validates each timed run. The original design used one warm-up plus seven measured blocks. Elapsed times and process memory readings depend on the system.

```sh
mkdir rerun-full
python -B run_joint.py --out rerun-full/replays.jsonl
python -B small_exact.py --out rerun-full/small_exact.json
python -B panel_frontier.py --out rerun-full/panel_frontier.json
python -B allpriority_anchor.py --all-panels --workers 4 --seconds 180 --out rerun-full/allpriority64.json
python -B verify_frontiers.py --small rerun-full/small_exact.json --all rerun-full/allpriority64.json --out rerun-full/frontier_audit.json
python -B trained_vjp.py --out rerun-full/trained_vjp.json
taskset -c 2 python -B native_bench.py --out rerun-full/cpu.json
python -B audit_results.py --results rerun-full
```

If the panel search reports unresolved cases on a slower host, increase its per-panel time limit. The recorded all-panel run finished all 64. Input hashes, discrete routing results and feasible witnesses can be compared exactly. Float-valued norms can vary in their final bits across BLAS implementations.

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

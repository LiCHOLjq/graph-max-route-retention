# In-Place Graph Max Aggregation with Exact Backward Winners

The merged study characterizes which overwritten rows preserve both the synchronous maximum and its original winning source. See the [joint experiment instructions](artifact/joint/README.md) for the closed-neighborhood computation, data acquisition, exact frontiers, trained loss replay and native CPU results. A physical row and its original source can be different. The [matched-peak orders](artifact/joint/results/priority_controls.json), [boundary sensitivity analysis](artifact/joint/results/boundary_v012.json), [self-winner masking results](artifact/joint/results/masked_replays.json), [paired CPU measurements](artifact/joint/results/paired_native.json) and [numerical portability check](artifact/joint/results/numeric_portability.json) accompany the revised analysis. The instructions below describe the original open-neighborhood backward controls.

# Preserving Gradient Routes under Load Caps in Graph Max Aggregation

This repository contains experiments for stable, single-winner neighborhood maxima. A shared source order resolves tied values. The primary objective limits writes to the busiest source/channel address during backpropagation. At a specified peak, the secondary objective minimizes changed winners relative to a reference order.

## Inputs and software

Use Python 3.12 and NumPy, SciPy (including `scipy.optimize.milp`), and Matplotlib. Linux, Bash, GCC with OpenMP, and `taskset` are needed for the full timing and training runs. The primary recorded environment used NumPy 2.5.5 and SciPy 1.18.1. Eight available physical cores are used by the CPU timing comparison. The audit of the supplied priority orders runs on one core.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.5.5 scipy==1.18.1 matplotlib
sha256sum -c SHA256SUMS
cd artifact
python fetch_inputs.py
python fetch_inputs.py --verify-only
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

The fetcher obtains six files directly from their publishers. It checks every SHA-256 before installation. For offline use, provision the same files under the filenames listed in `artifact/inputs/sources.json`, then run the verification command. The benchmark archives are external dependencies. The release includes author-generated results, model parameters, priority orders, protocols and source code.

Cora and CiteSeer use the LINQS benchmark distributions. Cornell and Texas use the WebKB preprocessing distributed with Geom-GCN at commit `1124af17444d7fd09686504ec46caa3f39f4f632`. The original WebKB data come from Carnegie Mellon. Please cite the original dataset authors and observe the providers' terms when obtaining or sharing raw inputs. [Sen et al.](https://doi.org/10.1609/aimag.v29i3.2157) · [WebKB](https://www.cs.cmu.edu/afs/cs.cmu.edu/project/theo-20/www/data/) · [Geom-GCN](https://openreview.net/forum?id=S1e2agrFvS)

## Read the results

The original 16 edit-cap cases are in `artifact/results/exact_*.json` and the feasible orders in `best_*.npz`. For the final Cora intervals, use `artifact/results/cora_extended/summary.json`. It combines extended solver runs and independently replayed feasible orders. A matching upper and lower bound closes an interval to numerical solver tolerance. An open interval retains both endpoints.

| Cora feature condition | Cap | Final changed cells |
| --- | ---: | ---: |
| One-bit class scores | 86 | 300–359 |
| One-bit class scores | 127 | 110–129 |
| Two-bit class scores | 86 | 188 |
| 16 original word features | 53 | 2,014 |

The `backward_raw.csv` and `backward_summary.csv` files describe a CPU replay. The matched FP32 training control uses three paired seeds and 75 snapshots. Its raw measurements are in `trained_pool_raw.json`. `trained_pool_duplicates.json` examines strictly positive redirections. Times and time-capped optimization bounds can vary by machine.

## Replay and regenerate

Start in `artifact/` after fetching the inputs. Audits write reports under `results/`. Run them in a working copy to preserve the exact archived bytes for checksum verification.

```sh
python audit_release.py
python audit_cora_extended.py
python audit_cora_word_rows.py
python trained_pool_control.py --audit
python star_dp.py
```

For a fresh run of the original experiment, execute `bash reproduce.sh`. It creates a temporary working directory. For the extended Cora search, set `CORA_CPUS` to four available physical CPU IDs separated by spaces and run `bash reproduce_cora_extended.sh`. This uses the archived starting orders and the earlier run comparison. Solver lower bounds are numerical. Replaying an order verifies its upper bound.

In a working copy, `python component_study.py --limit 17` verifies small components against exhaustive orders and replays all real component results. `python sensitivity.py cora` repeats the ID-permutation comparison; it also accepts `citeseer`, `cornell`, or `texas`. For the matched training run, pin `python trained_pool_control.py` to an available single CPU with `taskset`, keeping all three thread variables above at one. The script writes fitted arrays and measurements. Follow it with `python trained_pool_control.py --audit` and `python trained_pool_diagnostic.py` under the same affinity. `python plot_experimental_panels.py` and `python trained_pool_figure.py` regenerate result figures.

Archived protocols in `artifact/` document the exploratory design and subsequent held-out and training checks. The hardware record retains compiler, CPU placement, thread counts, and timing definitions. The SHA-256 manifest covers the distributed files before new data or local reports are added.

## TKDE revision after the v004 author-side review

The additional single-channel construction realizes binary features and peak six on a simple undirected graph. Its independently enumerated cover size agrees with exact routing on all 74 input graphs. The compulsory-load audit reconstructs 18 frozen tensors and 75 learned snapshots. On all learned snapshots, ID already meets the lower bound, hence the minimum edit objective is zero.

From the artifact directory, run these deterministic checks. Choose a new output path to preserve the archived observations.

    python single_channel_check.py --out results/single_channel_recheck.json
    python audit_forced_loads.py --out results/forced_loads_recheck.json

The new Linux timing campaign compares degree, smallest feasible ID, relocation and best feasible orders at the same cap. With eight available physical cores, run

    taskset -c 16-23 python reproduce_retention_costs.py --out results/new_costs

Replace CPU numbers for the local machine. This command regenerates the orders, verifies them directly on the input graph and feature tensors, and checks all timed scatter outputs against a serial reference. It uses 101 randomized paired blocks. Cora repair uses the archived number of proposals instead of a wall-clock stop, so its reported 75.94 seconds applies to one generation on the measured server. Citation-graph frozen score generation and compilation precede these timers.

The eight-thread median paired difference for the best Cora order versus degree was +15.995 microseconds, while preserving 8,668 additional reference winners. CiteSeer's 109-edit order versus 115-edit relocation had median paired difference -0.204 microseconds, with interquartile interval [-1.763, 1.885]. These measurements quantify route fidelity and execution cost at fixed peak. Raw measurements and checksums are in artifact/results/retention_costs. Absolute times should be compared within each randomized campaign.

The forced-load reanalysis is a deterministic local Windows replay, with its Python/NumPy/SciPy versions and source hashes recorded in the JSON. Server timings used the original Linux environment. The original artifact-v1.0 tag remains a reference for the initial experiments.

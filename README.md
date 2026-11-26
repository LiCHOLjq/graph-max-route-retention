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

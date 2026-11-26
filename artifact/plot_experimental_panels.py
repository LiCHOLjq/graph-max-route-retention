"""Rebuild vector result figures from archived experiment records."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT.parent / "figures"
TEAL, BROWN, PURPLE, GRAY = "#126a72", "#9b542b", "#69568e", "#536168"
INK, GRID = "#28373a", "#dfe5e4"
GRAPHS = {
    "cora": ("Cora", TEAL, "o"),
    "citeseer": ("CiteSeer", BROWN, "^"),
    "cornell": ("Cornell", PURPLE, "s"),
    "texas": ("Texas", GRAY, "D"),
}


def record(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#99a6a8")
    ax.tick_params(length=3, color="#99a6a8", pad=3)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.55)


def route_retention():
    from figure import read_cases

    cases = read_cases()
    supplemental = record("cora_extended/summary.json")
    cora, = [case for case in cases if case["label"] == "Cora"]
    refined, = [r for r in supplemental["cases"] if r["mode"] == "bit1" and r["cap"] == cora["cap"]]
    assert supplemental["status"] == "pass" and refined["cells"] == cora["cells"]
    assert cora["lower"] <= refined["lower"] <= refined["upper"] <= cora["best"]
    cora.update(lower=refined["lower"], best=refined["upper"])
    fig, ax = plt.subplots(figsize=(6.25, 3.18))
    fig.subplots_adjust(left=.137, right=.977, top=.843, bottom=.153)
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=.55)
    series = [("degree", "Degree order", BROWN, "D", .22),
              ("lex", "Smallest feasible ID first", PURPLE, "^", 0),
              ("best", "Best feasible", TEAL, "o", -.22)]
    for i, row in enumerate(cases):
        y = len(cases) - i - 1
        if i:
            ax.axhline(y + .5, color=GRID, lw=.55)
        for method, _, color, marker, offset in series:
            changed = row[method] * 100 / row["cells"]
            yy = y + offset
            caption = f"{changed:.2f}"
            if method == "best" and row["lower"] != row["best"]:
                lo = row["lower"] * 100 / row["cells"]
                ax.hlines(yy, lo, changed, colors=color, lw=1.25)
                ax.plot(lo, yy, color=color, marker="|", markersize=5)
                caption += f"  ({row['lower']}–{row['best']} edits)"
            ax.plot(changed, yy, marker=marker, markersize=4.3, color=color)
            ax.annotate(caption, (changed, yy), xytext=(4.8, 0),
                        textcoords="offset points", color=color, fontsize=8,
                        ha="left", va="center")
    ax.set(xlim=(0, 55), ylim=(-.5, len(cases)-.5), xticks=range(0, 51, 10),
           yticks=list(reversed(range(len(cases)))),
           yticklabels=[f"{r['label']}\n$P^*$ = {r['cap']}" for r in cases],
           xlabel="Receiver–channel cells with a changed winner (%)")
    ax.tick_params(axis="y", pad=6, length=0)
    handles = [Line2D([], [], marker=m, color=color, markersize=4.6, linestyle="none",
                      label=label) for _, label, color, m, _ in series]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(.53, .995), columnspacing=1.5, handletextpad=.37)
    fig.savefig(FIGURES / "route_retention.pdf",
                metadata={"Title": "One-bit winner changes at the minimum peak"})
    plt.close(fig)


def controls():
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.25, 2.90))
    fig.subplots_adjust(left=.088, right=.978, top=.84, bottom=.245, wspace=.37)
    for ax in (left, right):
        style_axes(ax)
    handles = []
    for name, (label, color, marker) in GRAPHS.items():
        handles.append(Line2D([], [], linestyle="none", marker=marker, color=color,
                              markersize=4.5, label=label))
        if name != "texas":
            row, = [r for r in record(f"{name}.json") if r["mode"] == "bit1"]
            fixed = row["freeze"]
            assert [r["fraction"] for r in fixed] == [.05, .25, 1.0]
            assert fixed[-1]["peak"] == row["peaks"]["id"]
            x = [0] + [100 * r["fraction"] for r in fixed]
            y = [row["peaks"]["opt"]] + [r["peak"] for r in fixed]
            assert y == sorted(y)
            left.plot(x, y, marker=marker, color=color, lw=1.35, markersize=4.0,
                      markeredgewidth=.55, markeredgecolor="white", clip_on=False)
        sensitivity = record(f"sensitivity_{name}.json")
        trials = sensitivity["trials"]
        assert len({r["seed"] for r in trials}) == 10
        assert all(r["degree_feasible"] and r["relocate_peak"] == sensitivity["k_star"]
                   for r in trials)
        x = [100 * r["degree_edits"] / r["n_cells"] for r in trials]
        y = [100 * r["relocate_edits"] / r["n_cells"] for r in trials]
        assert all(a > b for a, b in zip(x, y))
        right.scatter(x, y, c=color, marker=marker, s=16, edgecolors="white",
                      linewidths=.42, zorder=3, clip_on=False)
    left.set(xlim=(-2, 102), ylim=(0, 180), xticks=[0, 25, 50, 75, 100],
             yticks=[0, 40, 80, 120, 160], xlabel="Target share of receivers protected (%)",
             ylabel="Minimum peak (updates)")
    left.set_title("(a)  Protecting named receivers", loc="left", weight="semibold")
    right.set(xlim=(0, 40), ylim=(-1.5, 40), xticks=[0, 10, 20, 30, 40],
              yticks=[0, 10, 20, 30, 40], xlabel="Changed winners under degree order (%)",
              ylabel="Changed under relocation (%)")
    right.plot([0, 40], [0, 40], color="#899597", ls="--", lw=.75, zorder=1)
    right.text(8, 14.5, "Equal edits", fontsize=7.4, color=GRAY, rotation=33)
    right.set_title("(b)  Varying the reference IDs", loc="left", weight="semibold")
    fig.legend(handles=handles, ncol=4, frameon=False, loc="lower center",
               bbox_to_anchor=(.52, -.002), handlelength=1, columnspacing=1.4)
    fig.savefig(FIGURES / "controls.pdf", metadata={"Title": "Protected receivers and sensitivity to reference ID"})
    plt.close(fig)


def cpu_replay():
    with (RESULTS / "backward_raw.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (RESULTS / "backward_summary.csv").open(newline="") as stream:
        archived = {(r["case"], r["method"], int(r["threads"])): float(r["median_seconds"])
                    for r in csv.DictReader(stream)}
    assert len(rows) == 810 and all(r["verified"] == "1" for r in rows)
    cases = {name: {} for name in list(GRAPHS)[:3]}
    for r in rows:
        graph, regime = r["case"].split("_")
        if regime != "bit1":
            continue
        key = (int(r["threads"]), r["method"], int(r["block"]))
        assert key not in cases[graph]
        cases[graph][key] = 1e6 * float(r["seconds"])
    series = [
        (8, "id", "ID, 8 threads", GRAY, "s"),
        (8, "degree", "Degree, 8", BROWN, "D"),
        (8, "opt", "Peak-only, 8", TEAL, "o"),
        (1, "id", "ID, 1", PURPLE, "^"),
    ]
    fig, ax = plt.subplots(figsize=(6.25, 2.79))
    fig.subplots_adjust(left=.104, right=.981, top=.806, bottom=.146)
    style_axes(ax)
    for i, (graph, blocks) in enumerate(cases.items()):
        assert len(blocks) == 90
        for j, (threads, method, _, color, marker) in enumerate(series):
            values = [blocks[threads, method, b] for b in range(15)]
            center = i * 4.8 + j
            offsets = [center + .36 * (b - 7) / 7 for b in range(15)]
            mid = median(values)
            assert math.isclose(mid, 1e6 * archived[graph + "_bit1", method, threads])
            ax.scatter(offsets, values, c=color, s=12, marker=marker, linewidths=.35,
                       edgecolors="white", alpha=.83, zorder=3)
            ax.hlines(mid, center-.40, center+.40, colors=INK, linewidth=1.0, zorder=4)
    for x in (3.90, 8.70):
        ax.axvline(x, color=GRID, lw=.7)
    ax.set_yscale("log", base=2)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set(yticks=[8, 16, 32, 64, 128, 256], yticklabels=["8","16","32","64","128","256"],
           ylim=(7.25, 268), xlim=(-.66, 13.26), xticks=[1.5, 6.3, 11.1],
           xticklabels=[GRAPHS[g][0] for g in cases], ylabel="Scatter time (µs, log₂ scale)")
    ax.tick_params(axis="x", length=0, pad=6)
    handles = [Line2D([], [], marker=m, linestyle="none", color=color, markersize=4.5,
                      label=label) for _, _, label, color, m in series]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(.53, .99), columnspacing=1.1, handletextpad=.28)
    fig.savefig(FIGURES / "cpu_replay.pdf", metadata={"Title": "One-bit CPU replay by graph and route"})
    plt.close(fig)


if __name__ == "__main__":
    panels = {"retention": route_retention, "controls": controls, "cpu": cpu_replay}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=panels)
    choice = parser.parse_args().only
    FIGURES.mkdir(exist_ok=True)
    with plt.rc_context({"font.family":"DejaVu Sans", "font.size":8.0, "axes.titlesize":9.0,
                         "axes.labelsize":8.0, "axes.labelcolor":INK, "text.color":INK,
                         "xtick.labelcolor":INK, "ytick.labelcolor":INK, "pdf.fonttype":42}):
        for panel in ([panels[choice]] if choice else panels.values()):
            panel()

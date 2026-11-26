"""Render one-bit winner edits at each graph's minimum shared-order peak."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


RESULTS = Path(__file__).resolve().parent / "results"
GRAPHS = {"cora": "Cora", "citeseer": "CiteSeer", "cornell": "Cornell", "texas": "Texas"}
SERIES = [
    ("degree", "Degree order", "D", "#754518", 0.20),
    ("lex", "Smallest feasible ID first", "^", "#66558E", 0.00),
    ("best", "Best feasible", "o", "#006569", -0.20),
]


def read_cases():
    cases = []
    replay_path = RESULTS / "clean_replay.json"
    comparisons = []
    if replay_path.exists():
        comparisons = json.loads(replay_path.read_text())["comparisons"]
    for graph, label in GRAPHS.items():
        with (RESULTS / f"retention_{graph}.json").open() as src:
            row, = [r for r in json.load(src) if r["mode"] == "bit1" and r["cap"] == r["k_star"]]
        with (RESULTS / f"exact_{graph}.json").open() as src:
            answer, = [r for r in json.load(src) if r["mode"] == "bit1" and r["cap"] == row["cap"]]
        assert all(row["peaks"][method] == row["cap"] for method in ("degree", "lex"))
        lo, hi = answer["combined_lower"], answer["combined_upper"]
        for run in comparisons:
            if (run["graph"], run["mode"], run["cap"]) == (graph, "bit1", row["cap"]):
                lo, hi = max(lo, run["clean"][0]), min(hi, run["clean"][1])
        assert 0 <= lo <= hi <= row["edits"]["lex"]
        cases.append(dict(label=label, cap=row["cap"], cells=row["cells"], lower=lo,
                          degree=row["edits"]["degree"], lex=row["edits"]["lex"], best=hi))
    return cases


def main():
    cases = read_cases()
    width, height = 7.3, 4.45
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.labelcolor": "#263238", "text.color": "#263238"}):
        fig, ax = plt.subplots(figsize=(width, height))
        fig.subplots_adjust(left=0.145, right=0.965, top=0.79, bottom=0.234)
        fig.text(.055, .945, "Winner changes at the minimum peak", size=14, weight="bold")
        legend = [Line2D([], [], linestyle="none", marker=m, markersize=5.5,
                         color=color, label=label) for _, label, m, color, _ in SERIES]
        fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.046, .911),
                   ncol=3, frameon=False, handletextpad=.35, columnspacing=1.8)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#D9DEE0", linewidth=.65)
        for sep in (.5, 1.5, 2.5):
            ax.axhline(sep, color="#DFE2E4", linewidth=.65, zorder=0)
        for i, case in enumerate(cases):
            y = len(cases) - 1 - i
            pct = 100 / case["cells"]
            for method, _, marker, color, offset in SERIES:
                value, yy = case[method] * pct, y + offset
                if method == "best" and case["lower"] < case["best"]:
                    left = case["lower"] * pct
                    ax.hlines(yy, left, value, color=color, linewidth=1.45)
                    ax.plot(left, yy, marker="|", color=color, markersize=6)
                ax.plot(value, yy, marker=marker, color=color, markersize=4.8)
                ax.annotate(f"{value:.2f}", (value, yy), xytext=(5, 0),
                            textcoords="offset points", va="center", size=8.2, color=color)
        ax.set_xlim(0, 54)
        ax.set_xticks(range(0, 51, 10))
        ax.set_ylim(-.47, 3.47)
        ax.set_yticks([3, 2, 1, 0], [f"{c['label']}\n$K^*$ = {c['cap']}" for c in cases])
        ax.tick_params(axis="both", length=0, labelcolor="#344149")
        ax.tick_params(axis="y", pad=9)
        for which in ("top", "right", "left"):
            ax.spines[which].set_visible(False)
        ax.spines["bottom"].set_color("#9DA7AD")
        ax.set_xlabel("Destination–channel pairs with a changed winner (%)", labelpad=7)
        cora, = [c for c in cases if c["label"] == "Cora"]
        assert all(c["lower"] == c["best"] for c in cases if c is not cora)
        fig.text(.055, .075, f"Cora’s optimal edit count lies between {cora['lower']} and "
                 f"{cora['best']} of {cora['cells']:,} pairs (capped line).", size=8.5)
        fig.text(.055, .033, "The bounds coincide on CiteSeer, Cornell, and Texas. "
                 "All comparisons use one-bit features.", size=8.5)
        fig.savefig(RESULTS / "route_retention.png", dpi=320, facecolor="white",
                    metadata={"Description": "One-bit destination/channel winner changes relative to source ID, "
                              "as a percentage of the output cells, at the minimum shared peak. "
                              "Source tables: exact_*.json and retention_*.json."})
        plt.close(fig)


if __name__ == "__main__":
    main()

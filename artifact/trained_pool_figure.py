"""Plot all matched Cora snapshots from the recorded training diagnostic."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "results" / "trained_pool_raw.json"
OUTPUT = HERE.parent / "figures" / "trained_pool_gradients.pdf"
LAYERS = (
    ("act_rel", "ReLU output", "o", "-", "black"),
    ("pre_relu_rel", "Pre-ReLU", "s", (0, (5, 2.5)), "white"),
    ("projection_rel", "Projection weights", "^", (0, (1, 2)), "black"),
)


def main():
    rows = json.loads(SOURCE.read_text(encoding="utf8"))["epochs"]
    seeds = sorted({r["seed"] for r in rows})
    assert len(rows) == 75 and len(seeds) == 3
    with mpl.rc_context({"font.size": 9, "pdf.fonttype": 42,
                         "axes.labelcolor": "black", "text.color": "black"}):
        fig, axes = plt.subplots(1, 3, figsize=(6.25, 2.85), sharex=True, sharey=True)
        fig.subplots_adjust(left=.133, right=.989, bottom=.208, top=.780, wspace=.16)
        for ax, seed in zip(axes, seeds):
            records = sorted((r for r in rows if r["seed"] == seed), key=lambda r:r["epoch"])
            x = [r["epoch"] for r in records]
            assert x == list(range(1, 26))
            for field, name, marker, line, fill in LAYERS:
                y = np.array([r[field] for r in records])
                assert np.all(np.isfinite(y) & (y > 0))
                ax.plot(x, y, color="black", label=name, ls=line, lw=1.08,
                        marker=marker, markevery=4, ms=3.9, markerfacecolor=fill,
                        markeredgecolor="black", markeredgewidth=.82)
            ax.set_yscale("log", base=10)
            ax.set_ylim(7e-9, 1.4)
            decades = [0, -2, -4, -6, -8]
            ax.set_yticks(np.power(10., decades), [rf"$10^{{{d}}}$" for d in decades])
            ax.set_yticks(np.power(10., [-1,-3,-5,-7]), minor=True)
            ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
            ax.set_xlim(.3, 25.7)
            ax.set_xticks([1, 8, 16, 25])
            ax.set_title(f"Seed {seed}", fontsize=9.7, fontweight="semibold", pad=5)
            ax.tick_params(which="major", length=3, color="0.4", pad=2.5)
            ax.tick_params(which="minor", length=1.6, color="0.55")
            ax.spines[["top","right"]].set_visible(False)
            for side in ("left","bottom"):
                ax.spines[side].set_color("0.52")
            ax.grid(axis="y", color="0.85", lw=.5)
            ax.set_axisbelow(True)
        fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, frameon=False,
                   loc="upper center", bbox_to_anchor=(.54,1.005), handlelength=3.1)
        fig.text(.55, .035, "Training epoch", ha="center")
        fig.text(.007, .50, r"$\|g_{\mathrm{degree}}-g_{\mathrm{ID}}\|_2/\|g_{\mathrm{ID}}\|_2$"
                 "\n(log scale)",
                 va="center", ha="left", rotation=90, multialignment="center")
        fig.savefig(OUTPUT, metadata={"Title": "Reference-order sensitivity of Cora training gradients"})
        plt.close(fig)


if __name__ == "__main__":
    main()

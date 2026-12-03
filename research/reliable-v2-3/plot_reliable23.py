"""Plot unrestricted crossed-question and both-key scores from the sealed summary."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot(source, output):
    panels = json.loads(source.read_bytes())["panels"]
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(9, 6.7), constrained_layout=True)
    methods = [( -.24, "v22", "#898f94", "Historical v2.2 D"),
               (0, "matched", "#c48c3b", "Opposite supervision, same width"),
               (.24, "selected", "#236685", "Selected v2.3")]
    for col, (cell, title, floor) in enumerate((("2/0/immediate","Immediately after storage",.8),
                                                ("2/32/competing","After 32 competing writes",.65))):
        for row, (metric, label, threshold) in enumerate((("own_full","Individual answers",floor),("joint","Both answers",.8))):
            ax = axes[row,col]
            for dx, role, color, method in methods:
                cells = [panels[panel]["cells"][cell][f"{role}.{seed}"][metric] for panel in ("A","B") for seed in (201,202)]
                x = [i+dx for i in range(len(cells))]
                means = [v["mean"] for v in cells]
                errors = [[v["mean"]-v["ci95"][0] for v in cells],[v["ci95"][1]-v["mean"] for v in cells]]
                ax.bar(x, means, .21, color=color, label=method)
                ax.errorbar(x, means, yerr=errors, fmt="none", ecolor="#242424", capsize=2, lw=.9)
            ax.axhline(threshold, color="#464646", lw=.8, ls="--")
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=.16)
            ax.set_ylim(0,1.07)
            ax.set_xticks(range(4), ["A · 201","A · 202","B · 201","B · 202"])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.spines[["top","right"]].set_visible(False)
            if col == 0:
                ax.set_ylabel(label+" correct")
            if row == 0:
                ax.set_title(title)
            if row == 1:
                ax.set_xlabel("Panel and training seed")
    fig.suptitle("Native recall of two crossed bindings", fontsize=15)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=9, frameon=False)
    if output.exists():
        raise FileExistsError(output.name)
    fig.savefig(output, dpi=165, metadata={"Software":"Matplotlib"}, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    options = parser.parse_args()
    plot(options.summary, options.out)

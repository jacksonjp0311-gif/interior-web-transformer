"""Plot the closed, independently recounted two-fact v2.4 recall study."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

ARMS = (("A", "A   Inherited"), ("B_direct", "B   Direct"), ("B_gate", "B   Gated"),
        ("C_direct", "C   Direct"), ("C_gate", "C   Gated"))
CELLS = (("2/0/immediate", "Immediate"), ("2/32/unrelated", "32 unrelated writes"),
         ("2/32/competing", "32 competing writes"))
FITS = (("A", "201", "#115A80", "o"), ("A", "202", "#115A80", "o"),
        ("B", "201", "#A04419", "D"), ("B", "202", "#A04419", "D"))
INK, MUTED, GRID = "#182C3D", "#485D6B", "#D8E1E5"


def require(test, reason):
    if not test:
        raise ValueError(reason)


def observations(summary, recount):
    """Cross-check each plotted point with the recomputed integer outcome."""
    chosen = summary["selected_arm"]
    require(chosen in dict(ARMS) and recount["selected_arm"] == chosen, "Unknown or changed choice")
    require(summary["status"] in ("HOLD", "FULL") and summary["status"] == recount["decision"],
            "Expected completed qualification and matching decision")
    require(len(summary["raw_sha256"]) == 64 and summary["raw_sha256"] == recount["raw_sha256"],
            "Disagreement on raw evidence")
    require((recount["native_rows"], recount["native_cells"]) == (20160, 280), "Incomplete evidence")
    result = {}
    for cell, _ in CELLS:
        for arm, _ in ARMS:
            for split, seed, _, _ in FITS:
                recorded = summary["panels"][split]["cells"][cell][arm+"."+seed]
                counts = recount["details"][split]["arms"][arm][seed]["counts"][cell]["correct"]["full"]
                require((counts["n"], counts["paired_assignments"]) == (96, 48)
                        and len(set(recorded["groups"])) == 24, "Wrong crossed denominators")
                for metric, numerator, denominator in (("own_full", "hits", 96), ("joint", "all_queried_keys_hits", 48)):
                    stat = recorded[metric]
                    value, (low, high) = stat["mean"], stat["ci95"]
                    # Bootstrap weights can sum to one plus a single rounding unit.
                    require(0 <= value <= 1 and -1e-12 <= low <= value+1e-12 and
                            value-1e-12 <= high <= 1+1e-12 and low <= high and
                            math.isclose(value, counts[numerator]/denominator, rel_tol=0, abs_tol=1e-10),
                            "Invalid interval or mismatch with recounted accuracy")
                    result[metric, cell, arm, split, seed] = (value, low, high)
    return result


def plot(summary_path, recount_path, out):
    summary = json.loads(summary_path.read_bytes())
    counted = json.loads(recount_path.read_bytes())
    data = observations(summary, counted)
    selected = summary["selected_arm"]
    require(out.suffix.lower() == ".png", "Expected a PNG output file")
    if out.exists():
        raise FileExistsError(out.name)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": INK, "xtick.color": MUTED, "axes.unicode_minus": False})
    fig = plt.figure(figsize=(13.8, 10.2), facecolor="white")
    fig.text(.032, .955, "Native recall of two facts after context reset", fontsize=20, weight="bold")
    fig.text(.032, .919, "Full-vocabulary next-token accuracy with the correct bank. Each marker represents "
             "one panel and seed.", fontsize=11.5, color=MUTED)
    fig.text(.968, .958, "IWT  /  v2.4", ha="right", weight="bold", fontsize=11, color=MUTED)
    handles = [Line2D([], [], marker=mark, markersize=6, markeredgewidth=1.1, color=color,
                      markerfacecolor=color if seed == "201" else "white", lw=1.1, label=f"{p} · {seed}")
               for p, seed, color, mark in FITS]
    handles.append(Line2D([], [], color=INK, ls=(0, (4, 3)), lw=1.2, label="Accuracy threshold"))
    fig.text(.032, .878, "Panel · seed", fontsize=10.3, weight="bold", va="center")
    fig.legend(handles=handles, frameon=False, loc="center left", bbox_to_anchor=(.121, .878),
               ncols=5, borderaxespad=0, handlelength=2.1, columnspacing=1.6, fontsize=10.3)
    fig.text(.968, .878, "Shading marks the development choice", ha="right", va="center", fontsize=10.1,
             color="#215E55", bbox=dict(boxstyle="round,pad=0.32", facecolor="#E3F3EF", edgecolor="none"))
    fig.add_artist(Line2D([.032, .968], [.846, .846], transform=fig.transFigure, color=GRID, lw=1))
    for r, (metric, label, desc) in enumerate((
            ("own_full", "Individual answers", "96 queries per panel and seed"),
            ("joint", "Both answers correct", "48 assignments per panel and seed"))):
        heading, bottom = ((.811, .513), (.435, .137))[r]
        fig.text(.032, heading, label, weight="bold", fontsize=13.5, va="center")
        fig.text(.968, heading, desc, fontsize=10.1, ha="right", va="center", color=MUTED)
        for col, (cell, name) in enumerate(CELLS):
            left = .144 + col*.283
            ax = fig.add_axes([left, bottom, .225, .247])
            ax.set_xlim(-.026, 1.080)
            ax.set_ylim(4.48, -.48)
            ax.set_yticks([])
            ax.set_xticks([0, .25, .5, .75, 1])
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.tick_params(axis="x", labelsize=9.1, length=0, pad=5)
            for edge in ax.spines.values():
                edge.set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="x", lw=.75, color=GRID)
            threshold = .8 if r or col == 0 else .65
            ax.axvline(threshold, color=INK, ls=(0, (4, 3)), lw=1, zorder=1.8)
            ax.text(0, 1.038, name, fontsize=10.7, weight="bold", transform=ax.transAxes, color=INK)
            ax.text(1.158, 1.038, "Mean", fontsize=9.4, color=MUTED, ha="right", transform=ax.transAxes)
            for idx, (arm, arm_name) in enumerate(ARMS):
                active = arm == selected
                if active:
                    ax.axhspan(idx-.48, idx+.48, xmin=-.006, xmax=1.177, color="#E3F3EF",
                               clip_on=False, zorder=0, lw=0)
                if col == 0:
                    ax.text(-.06, idx, arm_name, va="center", ha="right", transform=ax.get_yaxis_transform(),
                            weight="bold" if active else "normal", color="#215E55" if active else INK, fontsize=10.9)
                values = []
                for k, (split, seed, color, marker) in enumerate(FITS):
                    m, lo, hi = data[metric, cell, arm, split, seed]
                    values.append(m)
                    y = idx + (k-1.5)*.195
                    ax.plot([lo, hi], [y, y], color=color, lw=1.25, solid_capstyle="round", zorder=3)
                    ax.plot(m, y, marker=marker, ms=4.8 if marker == "o" else 4.05, color=color,
                            mec=color, mew=1.0, mfc=color if seed == "201" else "white", zorder=4)
                ax.text(1.158, idx, f"{sum(values)/len(values):.1%}", transform=ax.get_yaxis_transform(),
                        ha="right", va="center", color=INK, weight="bold" if active else "normal", fontsize=9.8)
    fig.add_artist(Line2D([.032, .968], [.093, .093], transform=fig.transFigure, color=GRID, lw=1))
    fig.text(.032, .066, "A uses the inherited interface. B stores the normalized output row. C uses the robust "
             "margin search. Thresholds are 80% except for delayed individual answers (65%).", fontsize=9.5, color=MUTED)
    fig.text(.032, .043, "Intervals are pointwise 95% bootstrap estimates over 24 twin contexts per panel. "
             "The two seeds share those contexts. Means give equal weight to all four estimates.", fontsize=9.5, color=MUTED)
    fig.text(.032, .020, "The figure shows immediate and longest-delay outcomes. Qualification also requires "
             "shorter delays, paired control gains, binding, relative retention and language preservation.",
             fontsize=9.5, color=MUTED)
    try:
        with out.open("xb") as dest:
            fig.savefig(dest, dpi=180, format="png", metadata={"Software": "Matplotlib"})
    finally:
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for option in ("summary", "recount", "out"):
        ap.add_argument("--"+option, type=Path, required=True)
    args = ap.parse_args()
    plot(args.summary, args.recount, args.out)

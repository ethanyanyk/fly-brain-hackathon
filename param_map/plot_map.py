"""Draw param_map_A.csv and param_map_B.csv as heatmaps:  uv run --with matplotlib python plot_map.py"""
import csv
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

rows = [r for f in ("param_map_A.csv", "param_map_B.csv") for r in csv.DictReader(open(f))]


def vs_simple(r):
    return [float(r[k]) for k in ("fly - simple", "fly - simple lo", "fly - simple hi")]


def vs_best(r):  # against whichever simple rule did better in this cell
    key = "fly - simple" if float(r["simple"]) <= float(r["simple+memory"]) else "fly - simple+memory"
    return [float(r[k]) for k in (key, key + " lo", key + " hi")]


num = lambda v: 0.0 if v == "independent" else float(v)
maps = [("A", "noise_deg", "Camera noise (deg)", lambda v: f"{v:g}"),
        ("B", "gap_s", "Average gap length (s)", lambda v: "single frames" if v == 0 else f"{v:g}")]
cols = [(vs_simple, "Fly vs simple rule"), (vs_best, "Fly vs the better simple rule\n(with or without memory)")]
fig, axes = plt.subplots(2, 2, figsize=(11, 8.6), facecolor="white",
                         gridspec_kw=dict(hspace=0.45, wspace=0.5))
cmap = matplotlib.colormaps["RdBu_r"].with_extremes(bad="#e8e8e8")
norm = TwoSlopeNorm(vcenter=0, vmin=-6, vmax=6)
for r, (mp, ykey, ylabel, fmt) in enumerate(maps):
    sub = [x for x in rows if x["map"] == mp]
    xs = sorted({int(x["loss_pct"]) for x in sub})
    ys = sorted({num(x[ykey]) for x in sub})
    for c, (fn, title) in enumerate(cols):
        ax = axes[r, c]
        Z = np.full((len(ys), len(xs)), np.nan)
        for x in sub:
            i, j = ys.index(num(x[ykey])), xs.index(int(x["loss_pct"]))
            d, lo, hi = fn(x)
            Z[i, j] = d
            tie = lo <= 0 <= hi
            ax.text(j, i, f"{d:+.1f}" + ("\ntie" if tie else ""), ha="center", va="center",
                    fontsize=9, color="white" if abs(d) > 4 else "#1b1b1a",
                    fontweight="normal" if tie else "bold")
        for i in range(len(ys)):
            for j in range(len(xs)):
                if np.isnan(Z[i, j]):
                    ax.text(j, i, "not\npossible", ha="center", va="center", fontsize=7.5, color="#888")
        im = ax.imshow(Z, origin="lower", cmap=cmap, norm=norm, aspect="auto")
        ax.set_xticks(range(len(xs)), [f"{v}%" for v in xs])
        ax.set_yticks(range(len(ys)), [fmt(v) for v in ys])
        ax.set_xlabel("Frames lost")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.5)
cb = fig.colorbar(im, ax=axes, shrink=0.55, pad=0.03)
cb.set_label("Fly's error minus the rule's error (deg)\nblue = fly better,  red = fly worse")
fig.suptitle("Where does the fly circuit beat a simple rule?  Simulation, 342 runs per cell.\n"
             "Bold = 95% interval excludes zero; 'tie' = it doesn't.  Top maps: lost frames are independent single misses.",
             fontsize=11)
fig.savefig("param_map.png", dpi=160, bbox_inches="tight")

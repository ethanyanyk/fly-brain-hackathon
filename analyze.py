"""Aggregate results/*.json into a table and a figure (results/summary.csv, results/comparison.png)."""
import glob
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABELS = {
    "column": "Fly column (connectome-wired)",
    "column_dale": "Fly column, signs fixed (Dale)",
    "column_lamina_in": "Fly column, input at lamina",
    "random_internal": "Random wiring, fly input kept",
    "random_sparse": "Random wiring (same # weights)",
    "rnn_matched": "Dense RNN, param-matched",
    "mlp_matched": "MLP 7×7 input, param-matched",
    "rnn_32": "Dense RNN, 32 neurons",
    "column_randinit": "Fly wiring, shuffled init weights",
    "random_degree": "Degree-preserving shuffle",
    "column_dense": "Fully connected column",
    "column@randinit": "Fly wiring, random init",
    "random_degree@randinit": "Degree-preserving shuffle, random init",
    "random_sparse@randinit": "Random wiring, random init",
}
GROUP = {"column": "fly", "column_dale": "fly", "column_lamina_in": "fly",
         "random_internal": "random", "random_sparse": "random",
         "rnn_matched": "ann", "mlp_matched": "ann", "rnn_32": "ann",
         "column_randinit": "fly", "random_degree": "random", "column_dense": "ann",
         "column@randinit": "fly", "random_degree@randinit": "random", "random_sparse@randinit": "random"}
COLOR = {"fly": "#257de0", "random": "#f47230", "ann": "#00b894"}  # categorical slots 1-3
GROUP_NAME = {"fly": "FlyWire column", "random": "Random-wiring control", "ann": "Standard ANN"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"

rows = [json.load(open(f)) for f in glob.glob("results/*.json")
        if not f.split("/")[-1].startswith("val_")]
df = pd.DataFrame(rows)
summ = (df.groupby("model")
        .agg(params=("params", "first"), lr=("lr", "first"), seeds=("seed", "count"),
             test_mean=("test_acc", "mean"), test_std=("test_acc", "std"),
             test_min=("test_acc", "min"), test_max=("test_acc", "max"),
             train_mean=("train_acc", "mean"))
        .sort_values("test_mean"))
summ.insert(0, "description", summ.index.map(LABELS))
summ.round(4).to_csv("results/summary.csv")
print(summ.round(4).to_string())

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT, "font.family": "sans-serif"})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 7.6), gridspec_kw={"width_ratios": [1.15, 1]})

# panel 1: final test accuracy per model, every seed shown
order = summ.index.tolist()
for y, m in enumerate(order):
    c = COLOR[GROUP[m]]
    accs = df[df.model == m].test_acc.to_numpy() * 100
    a1.plot([0, accs.mean()], [y, y], color=c, lw=2, alpha=0.35, solid_capstyle="round")
    a1.scatter(accs, np.full_like(accs, y) + np.linspace(-0.12, 0.12, len(accs)), s=22,
               color=c, edgecolor="white", linewidth=1, zorder=3)
    a1.text(101.5, y, f"{accs.mean():.1f}%  ({int(summ.loc[m, 'params']):,} params)",
            va="center", color=TEXT, fontsize=9)
a1.set_yticks(range(len(order)), [LABELS[m] for m in order])
a1.set_xlim(0, 128)
a1.set_xticks(range(0, 101, 20))
a1.set_xlabel("MNIST test accuracy (%) — dots are 5 seeds")
a1.grid(axis="x", color=GRID, lw=0.8)
a1.set_axisbelow(True)
for s in ("top", "right", "left"):
    a1.spines[s].set_visible(False)
handles = [plt.Line2D([], [], marker="o", ls="", color=COLOR[g], label=GROUP_NAME[g])
           for g in ("fly", "random", "ann")]
a1.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, -0.24), ncol=3, frameon=False, fontsize=9)
a1.set_title("Final test accuracy (mean, params)", loc="left", color=TEXT, fontsize=12)

# panel 2: learning curves for the headline comparison
for m in ("column", "column@randinit", "random_sparse@randinit", "rnn_matched"):
    H = np.array([[h["test_acc"] for h in r] for r in df[df.model == m].history]) * 100
    mu, lo, hi = H.mean(0), H.min(0), H.max(0)
    ep = np.arange(1, len(mu) + 1)
    c = COLOR[GROUP[m]]
    ls = "--" if m == "column" else "-"
    a2.fill_between(ep, lo, hi, color=c, alpha=0.15, lw=0)
    a2.plot(ep, mu, color=c, lw=2, ls=ls)
    a2.text(ep[-1] + 0.6, mu[-1], {"column": "Fly, connectome init", "column@randinit": "Fly, random init",
            "random_sparse@randinit": "Random wiring", "rnn_matched": "Dense RNN"}[m],
            color=TEXT, va="center", fontsize=9)
a2.set_xlim(1, 56)
a2.set_xticks([1, 10, 20, 30, 40])
a2.set_ylim(0, 100)
a2.set_xlabel("epoch")
a2.set_ylabel("test accuracy (%) — line: mean, band: seed range")
a2.grid(axis="y", color=GRID, lw=0.8)
for s in ("top", "right"):
    a2.spines[s].set_visible(False)
a2.set_title("Learning curves (~423–442 params each)", loc="left", color=TEXT, fontsize=12)
fig.suptitle("One column of the right optic lobe (FlyWire v783, 32 neurons, 99 connections) "
             "trained on row-sequential MNIST with BPTT", x=0.01, ha="left", color=TEXT, fontsize=12)
fig.tight_layout()
fig.savefig("results/comparison.png", dpi=160)

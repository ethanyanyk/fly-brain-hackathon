"""Summarise the moving-edge experiments: accuracy table, ON vs OFF split, T4/T5 tuning, figure."""
import glob
import json
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import train_motion as tm

LABELS = {
    "dense_matched": "Dense RNN, param-matched",
    "random_sparse": "Random wiring",
    "random_degree": "Degree-preserving shuffle",
    "random_degree_local": "Shuffle, same between-column count",
    "patch": "Fly patch, random init",
    "patch_conn": "Fly patch, connectome init",
    "patch_nointer": "Fly patch, between-column wiring cut",
    "column_alone": "Single column",
}
GROUP = {"dense_matched": "ann", "random_sparse": "random", "random_degree": "random",
         "random_degree_local": "random", "patch": "fly", "patch_conn": "fly", "patch_nointer": "fly", "column_alone": "fly"}
COLOR = {"fly": "#257de0", "random": "#f47230", "ann": "#00b894"}
GROUP_NAME = {"fly": "FlyWire patch", "random": "Random-wiring control", "ann": "Standard ANN"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
CHANCE = 100 / tm.N_CLASSES

df = pd.DataFrame([json.load(open(f)) for f in glob.glob("results_motion/*.json")
                   if not f.split("/")[-1].startswith("val_")])
summ = (df.groupby("model").agg(params=("params", "first"), lr=("lr", "first"), seeds=("seed", "count"),
                                acc_mean=("acc", "mean"), acc_std=("acc", "std"),
                                acc_min=("acc", "min"), acc_max=("acc", "max"))
        .sort_values("acc_mean"))
summ.insert(0, "description", summ.index.map(LABELS))

# --- ON vs OFF accuracy and T4/T5 tuning, from saved checkpoints
X, Y = tm.make_batch(10000, tm.load_patch()[4], torch.Generator().manual_seed(99))
pol = (Y // tm.N_DIRS).numpy()
split, tuning = {}, []
for m in summ.index:
    if m == "dense_matched":
        continue
    on, off = [], []
    for s in range(5):
        model, colxy, _ = tm.build(m, s)
        model.load_state_dict(torch.load(f"results_motion/{m}_s{s}.pt"))
        model.eval()
        with torch.no_grad():
            pred = model(X).argmax(1).numpy()
        ok = pred == Y.numpy()
        on.append(ok[pol == 0].mean()); off.append(ok[pol == 1].mean())
        if m in ("patch", "patch_conn", "random_sparse"):
            # noiseless edges, 32 directions, both polarities, mid contrast and speed
            dirs = np.linspace(0, 2 * math.pi, 32, endpoint=False)
            resp = {}
            for p in (0, 1):
                th = torch.tensor(dirs, dtype=torch.float32)
                u = torch.stack([torch.cos(th), torch.sin(th)], 1)
                proj = u @ colxy.T
                sp = -2.0 + 0.6 * torch.arange(tm.T_STEPS).float()
                behind = torch.sigmoid((sp[None, :, None] - proj[:, None, :]) / 0.15)
                lum = 0.5 - 0.1 + 0.2 * behind if p == 0 else 0.5 + 0.1 - 0.2 * behind
                with torch.no_grad():
                    r = model.states(lum)[:, :, model.readout_idx].mean(1).numpy()  # (32, 8)
                resp[p] = r
            neu = tm.load_patch()[0]
            names = neu.cell_type.to_numpy()[model.readout_idx.numpy()]
            for k, name in enumerate(names):
                a_on, a_off = resp[0][:, k], resp[1][:, k]
                best = a_on if np.ptp(a_on) >= np.ptp(a_off) else a_off
                b = best - best.min()
                vec = (b * np.exp(1j * dirs)).sum() / max(b.sum(), 1e-9)
                tuning.append(dict(model=m, seed=s, cell=name,
                                   pol_pref="ON" if np.ptp(a_on) >= np.ptp(a_off) else "OFF",
                                   dsi=abs(vec), pref_dir=np.degrees(np.angle(vec)) % 360))
    split[m] = (np.mean(on) * 100, np.mean(off) * 100)
summ["acc_ON"] = summ.index.map(lambda m: split.get(m, (np.nan,))[0] / 100)
summ["acc_OFF"] = summ.index.map(lambda m: split.get(m, (np.nan, np.nan))[1] / 100)
summ.round(4).to_csv("results_motion/summary.csv")
print(summ.round(4).to_string())

tun = pd.DataFrame(tuning)
tun.to_csv("results_motion/t4t5_tuning.csv", index=False)
tun["family"] = tun.cell.str[:2]
tun["matches_biology"] = ((tun.family == "T4") & (tun.pol_pref == "ON")) | \
                         ((tun.family == "T5") & (tun.pol_pref == "OFF"))
print("\nT4 prefers ON / T5 prefers OFF (fraction of cells, all seeds):")
print(tun.groupby(["model", "family"]).matches_biology.mean().unstack().round(2))
print("\nmean direction-selectivity index:")
print(tun.groupby(["model", "family"]).dsi.mean().unstack().round(2))

# --- figure
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT, "font.family": "sans-serif"})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.2, 1]})
order = summ.index.tolist()
for y, m in enumerate(order):
    c = COLOR[GROUP[m]]
    accs = df[df.model == m].acc.to_numpy() * 100
    a1.plot([0, accs.mean()], [y, y], color=c, lw=2, alpha=0.35, solid_capstyle="round")
    a1.scatter(accs, np.full_like(accs, y) + np.linspace(-0.12, 0.12, len(accs)), s=22,
               color=c, edgecolor="white", linewidth=1, zorder=3)
    a1.text(101.5, y, f"{accs.mean():.1f}%  ({int(summ.loc[m, 'params']):,} params)",
            va="center", color=TEXT, fontsize=9)
a1.axvline(CHANCE * 2, color=TEXT2, lw=1, ls=":")
a1.text(CHANCE * 2 + 1, -0.6, "chance if polarity known", color=TEXT2, fontsize=8)
a1.set_yticks(range(len(order)), [LABELS[m] for m in order])
a1.set_xlim(0, 128)
a1.set_ylim(-0.8, len(order) - 0.5)
a1.set_xticks(range(0, 101, 20))
a1.set_xlabel("test accuracy, 16 classes (%) — dots are 5 seeds")
a1.grid(axis="x", color=GRID, lw=0.8)
a1.set_axisbelow(True)
for s in ("top", "right", "left"):
    a1.spines[s].set_visible(False)
a1.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=COLOR[g], label=GROUP_NAME[g])
                   for g in ("fly", "random", "ann")],
          loc="lower left", bbox_to_anchor=(0, -0.3), ncol=3, frameon=False, fontsize=9)
a1.set_title("Moving-edge direction × polarity", loc="left", color=TEXT, fontsize=12)

ms = [m for m in ("patch", "patch_conn", "random_degree_local", "random_degree", "random_sparse") if m in split]
xx = np.arange(len(ms))
for k, (lab, shade) in enumerate((("ON edges", 1.0), ("OFF edges", 0.45))):
    vals = [split[m][k] for m in ms]
    bars = a2.bar(xx + (k - 0.5) * 0.38, vals, 0.36, color=[COLOR[GROUP[m]] for m in ms],
                  alpha=shade, edgecolor="white", linewidth=2)
    for b, v in zip(bars, vals):
        a2.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}", ha="center", color=TEXT, fontsize=8)
SHORT = {"patch": "Fly\nrand. init", "patch_conn": "Fly\nconn. init",
         "random_degree_local": "Shuffle\nsame betw.-col.", "random_degree": "Degree\nshuffle",
         "random_sparse": "Random\nwiring"}
a2.set_xticks(xx, [SHORT[m] for m in ms], fontsize=9)
a2.set_ylim(0, 100)
a2.set_ylabel("accuracy on that polarity (%)")
a2.grid(axis="y", color=GRID, lw=0.8)
a2.set_axisbelow(True)
for s in ("top", "right"):
    a2.spines[s].set_visible(False)
a2.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#888888", alpha=a, label=l)
                   for l, a in (("ON edges (solid)", 1.0), ("OFF edges (faded)", 0.45))],
          frameon=False, fontsize=9, loc="upper left")
a2.set_title("ON vs OFF edges", loc="left", color=TEXT, fontsize=12)
neu = tm.load_patch()[0]
fig.suptitle(f"FlyWire right optic lobe: {neu.column.nunique()} neighbouring columns, {len(neu)} neurons, "
             f"{len(pd.read_csv('patch_edges.csv'))} connections — readout from the centre column's T4/T5 only",
             x=0.01, ha="left", color=TEXT, fontsize=12)
fig.tight_layout()
fig.savefig("results_motion/motion_comparison.png", dpi=160)

"""Summarise SAE comparisons: small column (results_sae/subject_s*.json) and the 127-column patch
(results_sae/big_subject_s*.json). Writes results_sae/summary_*.csv and results_sae/sae_comparison.png."""
import glob
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ORDER = ["neurons", "topk", "l1", "conn", "rewired", "randmask"]
LABEL = {"neurons": "Raw neurons", "topk": "TopK SAE", "l1": "L1 SAE", "conn": "Connectome SAE",
         "rewired": "Rewired-graph SAE", "randmask": "Random-group SAE"}
COLOR = {"neurons": "#8c8c8c", "topk": "#00b894", "l1": "#00b894", "conn": "#257de0",
         "rewired": "#f47230", "randmask": "#f47230"}
COLS = ["fvu", "l0", "selectivity", "split", "ablation_r", "lesion_r", "lesion_rank"]


def load(pattern):
    rows, feats = [], []
    for f in sorted(glob.glob(pattern)):
        d = json.load(open(f))
        for r in d["results"]:
            r = dict(r)
            for s, a in r.pop("feat_sel_vs_ablation", []):
                feats.append(dict(subject=d["subject_seed"], dict_kind=r["dict_kind"], sel=s, abl_r=a))
            r.pop("per_feature", None)
            for k, v in r.pop("lesion_r_by_kind", {}).items():
                r[f"lesion_r_{k}"] = v
            r["subject"] = d["subject_seed"]
            rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(feats)


def paired(df, x, y, col):
    a = df.groupby(["dict_kind", "subject"])[col].mean()
    d = (a.loc[x] - a.loc[y]).dropna()
    p = stats.ttest_1samp(d, 0).pvalue if len(d) > 1 else float("nan")
    return d.mean(), p


big, feats = load("results_sae/big_subject_s*.json")
extra = [c for c in big.columns if c.startswith("lesion_r_")] + ["splice_final", "splice_all"]
summ = big.groupby("dict_kind")[COLS + extra].mean().reindex(ORDER)
summ.round(3).to_csv("results_sae/summary_big.csv")
print(f"127-column patch: {big.subject.nunique()} trained networks x SAE seeds")
print(summ[COLS + ["splice_final"]].round(3).to_string())
for x, y in [("conn", "topk"), ("conn", "l1"), ("conn", "rewired"), ("conn", "randmask"), ("topk", "l1")]:
    out = [f"{c} {paired(big, x, y, c)[0]:+.3f} (p={paired(big, x, y, c)[1]:.2f})"
           for c in ("selectivity", "split", "ablation_r", "lesion_r", "fvu")]
    print(f"  {x} - {y}: " + "; ".join(out))
if len(feats):
    for k in ORDER:
        f = feats[feats.dict_kind == k]
        if len(f) > 10:
            print(f"  per-feature Spearman(selectivity, ablation r) {k:9s}: "
                  f"{stats.spearmanr(f.sel, f.abl_r)[0]:+.2f} (n={len(f)})")

small, _ = load("results_sae/subject_s*.json")
small.groupby(["k", "dict_kind"], dropna=False)[COLS].mean().round(3).to_csv("results_sae/summary_small.csv")

# figure: big-patch scores, one panel per question
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#e5e5e5", "axes.labelcolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#191919"})
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
panels = [("selectivity", "1. Splitting: digit selectivity of units\n(higher = more monosemantic)"),
          ("ablation_r", "2. Predicting perturbations: feature ablation\n(r between label and effect)"),
          ("fvu", "Cost: unexplained variance\n(lower = more faithful)")]
for ax, (col, title) in zip(axes, panels):
    for y, k in enumerate(ORDER[::-1]):
        v = big[big.dict_kind == k].groupby("subject")[col].mean().to_numpy()
        if not len(v):
            continue
        ax.plot([0, v.mean()], [y, y], color=COLOR[k], lw=2, alpha=0.35)
        ax.scatter(v, np.full(len(v), y) + np.linspace(-0.1, 0.1, len(v)), color=COLOR[k], s=24,
                   edgecolor="white", linewidth=1, zorder=3)
        ax.text(ax.get_xlim()[1] if False else v.mean(), y + 0.28, f"{v.mean():.2f}", fontsize=8,
                color="#191919", ha="center")
    ax.set_title(title, loc="left", fontsize=10, color="#191919")
    ax.grid(axis="x", color="#e5e5e5")
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
axes[0].set_yticks(range(len(ORDER)), [LABEL[k] for k in ORDER[::-1]])
fig.suptitle("SAEs on the fly optic-lobe patch trained on MNIST (127 columns, 3,830 neurons) — "
             "dots are trained networks", x=0.01, ha="left", fontsize=12, color="#191919")
fig.tight_layout()
fig.savefig("results_sae/sae_comparison.png", dpi=160)

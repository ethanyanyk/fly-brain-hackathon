import json, sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, ".")
import big_mnist as B
from scipy import stats
torch.set_num_threads(4)
Xtr, Ytr, Xte, Yte = B.load_data()
neu = B.load_graph()[0]; types = neu.type.to_numpy()
Xp, Yp = Xte[:2000], Yte[:2000]
for s in (0, 1, 2):
    d = json.load(open(f"results_sae/big_subject_s{s}.json"))
    names, D = d["perturbations"], np.array(d["damage"])
    m = B.build(s); m.load_state_dict(torch.load(f"results_big/eyenet_s{s}.pt")); m.eval()
    outset = set(m.outputs.tolist())
    leaves, states = [], []
    def hook(t, h):
        e = torch.zeros_like(h, requires_grad=True); leaves.append(e); states.append(h.detach()); return h + e
    lg = m(Xp, hook=hook)
    lp = F.log_softmax(lg, 1)
    G = []  # per digit: gradient of mean log p(correct) wrt every state, every step
    for c in range(10):
        g = torch.autograd.grad(lp[Yp == c, c].mean(), leaves, retain_graph=True)
        G.append(torch.stack([(gi * li)[Yp == c].sum(0) for gi, li in zip(g, states)]).sum(0))
    G = torch.stack(G).detach().numpy()     # (10, n): first-order effect of zeroing each cell at all steps
    res = {"upstream-only type": [], "type with readout cells": [], "scotoma": []}
    for i, n in enumerate(names):
        if np.abs(D[i]).mean() < 1e-3: continue
        if n.startswith("type"):
            idx = np.where(types == n[5:])[0]
            key = "type with readout cells" if idx[0] in outset else "upstream-only type"
        elif n.startswith("scotoma"):
            key = "scotoma"
            c = int(n.split(":")[1]); cols = neu.groupby("column_id")[["p","q"]].first()
            dd = cols.to_numpy() - cols.loc[c].to_numpy()
            near = cols.index[(np.abs(dd[:,0])+np.abs(dd[:,1])+np.abs(dd[:,0]-dd[:,1]))/2 <= 1]
            idx = np.where(neu.column_id.isin(near))[0]
        else: continue
        pred = G[:, idx].sum(1)           # = predicted drop in log p per digit (sign: removing h)
        res[key].append((n, stats.pearsonr(pred, D[i])[0]))
    print(f"subject {s}, gradient predictor (includes dynamics):")
    for k, v in res.items():
        print(f"   {k:24s} n={len(v):2d}  r={np.mean([r for _, r in v]):+.2f}")
    if s == 0:
        print("   upstream types:", ", ".join(f"{n[5:]} {r:+.2f}" for n, r in res["upstream-only type"]))

import json, sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, ".")
import big_mnist as B
from scipy import stats
torch.set_num_threads(4)
Xtr, Ytr, Xte, Yte = B.load_data()
neu = B.load_graph()[0]; types = neu.type.to_numpy()
for s in (0, 1, 2):
    d = json.load(open(f"results_sae/big_subject_s{s}.json"))
    names = d["perturbations"]; D = np.array(d["damage"])          # (perts, 10 digits)
    kind = np.array([n.split(":")[0] for n in names])
    big = np.abs(D).mean(1) > 1e-3
    common = D[big].mean(0)
    # 1. how much of each lesion's digit profile is just the shared "fragility" profile
    r_common = [stats.pearsonr(D[i], common)[0] for i in np.where(big)[0]]
    # 2. direct-readout predictor: zero lesioned cells in the FINAL state only, push through readout
    m = B.build(s); m.load_state_dict(torch.load(f"results_big/eyenet_s{s}.pt")); m.eval()
    Xp, Yp = Xte[:2000], Yte[:2000]
    with torch.no_grad():
        lg, H = m(Xp, return_states=True); Hf = H[:, -1]
        def lp(l): return torch.stack([F.log_softmax(l, 1)[Yp == c, c].mean() for c in range(10)])
        base = lp(lg); outset = set(m.outputs.tolist())
        r_direct, r_dyn, frac_out = [], [], []
        for i, n in enumerate(names):
            if not big[i] or n.startswith("edge"): continue
            if n.startswith("type"): idx = np.where(types == n[5:])[0]
            elif n.startswith("neuron"): idx = [int(n[7:])]
            else:
                c = int(n.split(":")[1]); cols = neu.groupby("column_id")[["p","q"]].first()
                dd = cols.to_numpy() - cols.loc[c].to_numpy()
                near = cols.index[(np.abs(dd[:,0])+np.abs(dd[:,1])+np.abs(dd[:,0]-dd[:,1]))/2 <= 1]
                idx = np.where(neu.column_id.isin(near))[0]
            h = Hf.clone(); h[:, idx] = 0
            pd_ = (base - lp(m.readout(h[:, m.outputs]))).numpy()
            frac_out.append(np.mean([j in outset for j in idx]))
            if pd_.std() > 1e-9: r_direct.append((kind[i], stats.pearsonr(pd_, D[i])[0]))
    print(f"subject {s}: corr of each lesion's damage profile with the average profile: "
          f"median {np.median(r_common):.2f}")
    for k in ("type", "scotoma", "neuron"):
        v = [r for kk, r in r_direct if kk == k]
        print(f"   direct-readout predictor r ({k}, n={len(v)}): {np.mean(v):+.2f}")
    print("   average damage by digit:", np.round(common / common.max(), 2))

"""Default vs connectome-informed SAEs on the 127-column optic-lobe patch trained on MNIST.

Subject: EyeNet (big_mnist.py), 3,830 neurons, 20,349 connections, results_big/eyenet_s{seed}.pt.
Dictionaries (7,660 features = 2 per neuron, TopK k=32 unless L1), trained on hidden states from all
8 steps of 10k training images:
  neurons, topk, l1 (lambda matched to L0 ~ 32), conn (feature f anchored on neuron f % n, decoder
  limited to that neuron + its direct synaptic partners), rewired (same, degree-preserving rewired
  graph), randmask (same sizes, random neurons).
Perturbations (shared by all dictionaries), on 2,000 test images:
  31 cell-type silencings, 19 local scotomas (all neurons in 7-column disks), 150 random neurons,
  150 random connection cuts. Damage per digit = drop in mean log p(correct) for that digit.
Scores: as in sae_mnist.py (fidelity, selectivity, split, feature-ablation r, lesion r / rank),
with final-step splice accuracy added.
"""
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

import big_mnist as B
from sae_mnist import SAE, NeuronDict, class_means, selectivity

torch.set_num_threads(4)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
K, T_INT, N_PERT = 32, 4, 2000


def train_sae(Xs, n, m, kind, seed, k=K, l1=0.0, mask=None, steps=2500, bs=1024):
    torch.manual_seed(seed)
    sae = SAE(n, m, kind, k, l1, mask).to(DEV)
    with torch.no_grad():
        sae.b_dec.copy_(Xs.mean(0))
    opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        x = Xs[torch.randint(0, len(Xs), (bs,), generator=g).to(DEV)]
        xh, z = sae(x)
        loss = ((xh - x) ** 2).sum(-1).mean() + (l1 * z.sum(-1).mean() if l1 else 0)
        opt.zero_grad(); loss.backward(); opt.step(); sae.renorm()
    return sae.cpu().eval()


def masks(pre, post, n, m, rng, mode):
    if mode == "rewired":
        pre, post = pre.copy(), post.copy()
        E = set(zip(pre.tolist(), post.tolist()))
        for _ in range(10 * len(pre)):
            a, b = rng.integers(0, len(pre), 2)
            u, v, x, y = pre[a], post[a], pre[b], post[b]
            if a == b or u == y or x == v or (u, y) in E or (x, v) in E:
                continue
            E -= {(u, v), (x, y)}; E |= {(u, y), (x, v)}
            post[a], post[b] = y, v
    nb = [set() for _ in range(n)]
    for a, b in zip(pre.tolist(), post.tolist()):
        nb[a].add(b); nb[b].add(a)
    nb = [s | {i} for i, s in enumerate(nb)]
    if mode == "randmask":
        nb = [{i} | set(rng.choice(n, len(s) - 1, replace=False).tolist()) for i, s in enumerate(nb)]
    mask = torch.zeros(n, m)
    for f in range(m):
        mask[list(nb[f % n]), f] = 1
    return mask


def logp_by_class(logits, Y):
    lp = F.log_softmax(logits, 1)[torch.arange(len(Y)), Y]
    return torch.stack([lp[Y == c].mean() for c in range(10)])


def main(seed):
    neu, e, pre, post = B.load_graph()
    Xtr, Ytr, Xte, Yte = B.load_data()
    model = B.build(seed)
    model.load_state_dict(torch.load(f"results_big/eyenet_s{seed}.pt"))
    model.eval()
    n, m = model.n, 2 * model.n
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        tri = torch.tensor(rng.choice(len(Xtr), 10000, replace=False))
        _, Htr = model(Xtr[tri], return_states=True)
        logits_te, Hte = model(Xte, return_states=True)
    base_acc = float((logits_te.argmax(1) == Yte).float().mean())
    Xs = Htr.reshape(-1, n).to(DEV)
    Xp, Yp = Xte[:N_PERT], Yte[:N_PERT]
    base_lp = logp_by_class(logits_te[:N_PERT], Yp)
    print(f"subject {seed}: acc {base_acc:.4f}, {n} neurons", flush=True)

    # ---- perturbations (shared)
    perts = []  # (name, {neuron: share}) ; damage vector
    types = neu.type.to_numpy()
    for t in sorted(set(types)):
        perts.append((f"type:{t}", {int(i): 1.0 for i in np.where(types == t)[0]}))
    cols = neu.groupby("column_id")[["p", "q"]].first()
    centres = cols.sample(19, random_state=seed).index
    for c in centres:
        d = cols[["p", "q"]].to_numpy() - cols.loc[c].to_numpy()
        near = cols.index[(np.abs(d[:, 0]) + np.abs(d[:, 1]) + np.abs(d[:, 0] - d[:, 1])) / 2 <= 1]
        perts.append((f"scotoma:{c}", {int(i): 1.0 for i in np.where(neu.column_id.isin(near))[0]}))
    for i in rng.choice(n, 150, replace=False):
        perts.append((f"neuron:{i}", {int(i): 1.0}))
    absH = Hte.abs().mean((0, 1))
    w = model.w.detach()
    inabs = torch.zeros(n).index_add(0, model.post, w.abs() * absH[model.pre])
    edge_ids = rng.choice(len(pre), 150, replace=False)
    for k in edge_ids:
        i, j = int(post[k]), int(pre[k])
        perts.append((f"edge:{j}->{i}", {i: float(w[k].abs() * absH[j] / inabs[i])}))
    damage = []
    t0 = time.time()
    with torch.no_grad():
        for (name, lesion), k in zip(perts, [None] * (len(perts) - 150) + list(edge_ids)):
            if name.startswith("edge"):
                ww = w.clone(); ww[k] = 0
                lg = model(Xp, w=ww)
            else:
                lg = model(Xp, lesion=torch.tensor(list(lesion.keys())))
            damage.append(base_lp - logp_by_class(lg, Yp))
    damage = torch.stack(damage)
    print(f"{len(perts)} perturbations in {time.time() - t0:.0f}s; median mean-damage {damage.mean(1).median():.4f}", flush=True)

    # ---- dictionaries
    def score(D, name):
        with torch.no_grad():
            Ht = Hte[:N_PERT].reshape(-1, n)
            Z = D.encode(Ht)
            Dd = D.dec()
            neuron_dict = isinstance(D, NeuronDict)
            rec = Ht if neuron_dict else Z @ Dd.T + D.b_dec
            fvu = float(((rec - Ht) ** 2).sum() / ((Ht - Ht.mean(0)) ** 2).sum())
            l0 = float((Z > 0).float().sum(-1).mean())
            recon = (lambda h: h) if neuron_dict else (lambda h: D.encode(h) @ Dd.T + D.b_dec)
            splice_final = float((model(Xp, hook=lambda t, h: recon(h) if t == B.T_STEPS - 1 else h).argmax(1) == Yp).float().mean())
            splice_all = float((model(Xp, hook=lambda t, h: recon(h)).argmax(1) == Yp).float().mean())

            Zf = D.encode(Hte[:, -1]); Pm = class_means(Zf, Yte); freq = (Zf > 0).float().mean(0)
            alive = freq > 1e-3; sel = selectivity(Pm); wts = freq * alive
            sel_w = float((sel * wts).sum() / wts.sum())
            load = Dd ** 2
            nd = NeuronDict(Hte[:, -1].mean(0), n); Zn = nd.encode(Hte[:, -1])
            Pn = class_means(Zn, Yte); fn = (Zn > 0).float().mean(0); seln = selectivity(Pn)
            own = (seln.view(n, 2) * fn.view(n, 2)).sum(1) / fn.view(n, 2).sum(1).clamp_min(1e-9)
            lw = load * wts[None]
            feat_sel = (lw * sel[None]).sum(1) / lw.sum(1).clamp_min(1e-12)
            split = float((feat_sel - own)[lw.sum(1) > 0].mean())

            # feature ablation at T_INT (up to 150 features active on >1% of inputs)
            Zt = D.encode(Hte[:N_PERT, T_INT]); Pt = class_means(Zt, Yp)
            cand = torch.where((Zt > 0).float().mean(0) > 0.01)[0]
            cand = cand[torch.randperm(len(cand), generator=torch.Generator().manual_seed(0))[:150]]
            rs, ws, feat_records = [], [], []
            base_logits = logits_te[:N_PERT]
            for f in cand.tolist():
                hook = lambda t, h, f=f: h - D.encode(h)[:, f:f + 1] * Dd[:, f] if t == T_INT else h
                dl = (model(Xp, hook=hook) - base_logits).mean(0); dl = dl - dl.mean()
                pred = -(Pt[f] - Pt[f].mean())
                if dl.abs().sum() > 1e-7 and pred.abs().sum() > 1e-9:
                    r = stats.pearsonr(pred.numpy(), dl.numpy())[0]
                    rs.append(r); ws.append(float((Zt[:, f] > 0).float().mean()))
                    feat_records.append((float(selectivity(Pt[f:f + 1])[0]), float(r)))
            abl_r = float(np.average(rs, weights=ws))

            # lesion prediction (same recipe for every dictionary): apply the lesion to the
            # final state only (no dynamics), encode, and weight each feature's lost activation in
            # each digit by that feature's digit preference
            Hf = Hte[:N_PERT, -1].to(DEV)
            Ddev = Dd.to(DEV)
            enc = (lambda h: nd_dev.encode(h)) if neuron_dict else (lambda h: D_dev.encode(h))
            if neuron_dict:
                nd_dev = NeuronDict(Hte[:, -1].mean(0).to(DEV), n); nd_dev.D = nd_dev.D.to(DEV)
            else:
                D_dev = D.to(DEV)
            Z0 = enc(Hf)
            pref = (Pm / Pm.sum(1, keepdim=True).clamp_min(1e-12) * alive[:, None]).to(DEV)
            onehot = F.one_hot(Yp, 10).float().to(DEV); counts = onehot.sum(0)
            rl, ptot, atot, rl_kind = [], [], [], {}
            for (pname, lesion), dmg in zip(perts, damage):
                idx = torch.tensor(list(lesion.keys()), device=DEV)
                sh = torch.tensor(list(lesion.values()), device=DEV)
                Hl = Hf.clone(); Hl[:, idx] = Hl[:, idx] * (1 - sh)
                lost = (Z0 - enc(Hl)).clamp_min(0)                  # (images, units)
                lost_c = (onehot.T @ lost) / counts[:, None]           # (10, units)
                pred = (lost_c * pref.T).sum(1).cpu()
                ptot.append(float(pred.sum())); atot.append(float(dmg.mean()))
                if dmg.abs().mean() > 1e-3 and pred.std() > 0:
                    r = stats.pearsonr(pred.numpy(), dmg.numpy())[0]
                    rl.append(r); rl_kind.setdefault(pname.split(":")[0], []).append(r)
            if not neuron_dict:
                D.cpu()
            res = dict(fvu=fvu, l0=l0, splice_final=splice_final, splice_all=splice_all,
                       selectivity=sel_w, split=split, ablation_r=abl_r,
                       lesion_r=float(np.mean(rl)), lesion_rank=float(stats.spearmanr(ptot, atot)[0]),
                       lesion_r_by_kind={k: float(np.mean(v)) for k, v in rl_kind.items()},
                       n_alive=int(alive.sum()), feat_sel_vs_ablation=feat_records)
        print(name, {k: round(v, 3) for k, v in res.items() if isinstance(v, float)},
              {k: round(v, 3) for k, v in res["lesion_r_by_kind"].items()}, flush=True)
        return res

    out = [dict(dict_kind="neurons", sae_seed=None, **score(NeuronDict(Hte[:, -1].mean(0), n), "neurons"))]
    # lambda for L1: match L0 ~ K with short runs
    lam, gap = None, 1e9
    for l in (0.03, 0.1, 0.3, 1.0, 3.0):
        s = train_sae(Xs, n, m, "l1", 0, l1=l, steps=800)
        l0 = float((s.encode(Xs[:5000].cpu()) > 0).float().sum(-1).mean())
        print(f"  l1 lambda {l}: L0 {l0:.1f}", flush=True)
        if abs(l0 - K) < gap:
            lam, gap = l, abs(l0 - K)
    for sae_seed in range(2):
        srng = np.random.default_rng(1000 * seed + sae_seed)
        cfg = {"topk": dict(kind="topk"), "l1": dict(kind="l1", l1=lam)}
        for mode in ("conn", "rewired", "randmask"):
            cfg[mode] = dict(kind="topk", mask=masks(pre, post, n, m, srng, mode))
        for name, kw in cfg.items():
            t0 = time.time()
            sae = train_sae(Xs, n, m, kw["kind"], sae_seed, l1=kw.get("l1", 0.0), mask=kw.get("mask"))
            r = score(sae, f"{name} s{sae_seed} ({time.time() - t0:.0f}s)")
            out.append(dict(dict_kind=name, sae_seed=sae_seed, **r))
            json.dump(dict(subject_seed=seed, base_acc=base_acc, l1_lambda=lam,
                           perturbations=[p[0] for p in perts], damage=damage.tolist(), results=out),
                      open(f"results_sae/big_subject_s{seed}.json", "w"))


if __name__ == "__main__":
    main(int(sys.argv[1]))

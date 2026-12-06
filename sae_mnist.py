"""Default vs connectome-informed sparse autoencoders on the MNIST-trained fly column.

Subject: the FlyWire column RNN (32 neurons, 99 connections) trained on row-sequential MNIST
(results/column_s{0..4}.pt). SAEs are trained on its hidden state h_t (32-d), all time steps.

Dictionaries compared (128 features, sparsity matched):
  neurons      the trivial dictionary: +/- each neuron's deviation from its mean (64 units)
  topk         TopK SAE (Gao et al. 2024)
  l1           ReLU SAE with an L1 penalty (Bricken et al. 2023), lambda set to match L0
  conn         TopK SAE whose features are each anchored on one neuron and may only load on that
               neuron and its direct synaptic partners (in or out) in the connectome
  rewired      same, neighbourhoods taken from a degree-preserving rewiring of the column
  randmask     same, random neuron sets of the same sizes as the connectome neighbourhoods

Scores
  fidelity      fraction of variance unexplained; accuracy with the state replaced by its
                reconstruction at every step
  selectivity   1 - normalised entropy of a unit's mean activation over the 10 digits (final
                step), frequency-weighted. "Split" = selectivity of the units that load on a
                neuron minus that neuron's own selectivity.
  feature_ablation  remove one unit's contribution at step T_INT, run the network on; Pearson r
                between the change in logits (centred over classes) and the change predicted by
                the unit's digit profile at T_INT
  lesion        silence each neuron (32) and cut each connection (99); Pearson r over digits
                between the actual per-digit accuracy loss and the loss predicted from the
                dictionary alone: sum over units of (unit's load on the lesioned neuron) x
                (unit's per-digit mean activation). A cut j->i is a partial lesion of i, scaled
                by that connection's share of i's input. Also Spearman across lesions of the
                predicted vs actual total damage.
"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from torchvision import datasets, transforms

import train as T

torch.set_num_threads(4)
M_FEAT, T_INT, SAE_STEPS = 128, 20, 4000


# ----------------------------------------------------------------------------- subject model
def load_subject(seed):
    m, _ = T.build("column", seed)
    m.load_state_dict(torch.load(f"results/column_s{seed}.pt"))
    m.eval()
    return m


def run(m, X, hook=None, lesion=None, W=None):
    """Forward pass returning (logits, states[B, T, n]); optional per-step hook, neuron lesion."""
    W = m.weight_matrix() if W is None else W
    B = X.shape[0]
    h = torch.zeros(B, m.n)
    zero = torch.zeros(B, 28)
    out = []
    for t in range(28 + m.settle):
        xt = X[:, t] if t < 28 else zero
        h = torch.tanh((h @ W.T + m.b).index_add(1, m.inputs, m.U(xt)))
        if lesion is not None:
            h = h.clone(); h[:, lesion] = 0
        if hook is not None:
            h = hook(t, h)
        out.append(h)
    return m.readout(h[:, m.outputs]), torch.stack(out, 1)


# ----------------------------------------------------------------------------- dictionaries
class SAE(torch.nn.Module):
    def __init__(self, n, m, kind, k=8, l1=0.0, mask=None):
        super().__init__()
        self.kind, self.k, self.l1 = kind, k, l1
        self.W_enc = torch.nn.Parameter(torch.randn(m, n) / n ** 0.5)
        self.b_enc = torch.nn.Parameter(torch.zeros(m))
        self.W_dec = torch.nn.Parameter(torch.randn(n, m))
        self.b_dec = torch.nn.Parameter(torch.zeros(n))
        self.register_buffer("mask", torch.ones(n, m) if mask is None else mask)
        self.renorm()

    def dec(self):
        return self.W_dec * self.mask

    @torch.no_grad()
    def renorm(self):
        D = self.W_dec * self.mask
        self.W_dec.copy_(D / D.norm(dim=0, keepdim=True).clamp_min(1e-8))

    def encode(self, x):
        z = F.relu((x - self.b_dec) @ self.W_enc.T + self.b_enc)
        if self.kind == "topk":
            v, i = z.topk(self.k, dim=-1)
            z = torch.zeros_like(z).scatter(-1, i, v)
        return z

    def forward(self, x):
        z = self.encode(x)
        return z @ self.dec().T + self.b_dec, z


def train_sae(Xs, n, kind, seed, k=8, l1=0.0, mask=None):
    torch.manual_seed(seed)
    sae = SAE(n, M_FEAT, kind, k, l1, mask)
    with torch.no_grad():
        sae.b_dec.copy_(Xs.mean(0))
    opt = torch.optim.Adam(sae.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    for step in range(SAE_STEPS):
        x = Xs[torch.randint(0, len(Xs), (4096,), generator=g)]
        xh, z = sae(x)
        loss = ((xh - x) ** 2).sum(-1).mean()
        if l1:
            loss = loss + l1 * z.sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sae.renorm()
    sae.eval()
    return sae


class NeuronDict:
    """Trivial dictionary: unit 2i = positive deviation of neuron i, 2i+1 = negative deviation."""

    def __init__(self, mean, n):
        self.mean = mean
        D = torch.zeros(n, 2 * n)
        for i in range(n):
            D[i, 2 * i], D[i, 2 * i + 1] = 1, -1
        self.D = D

    def encode(self, x):
        d = x - self.mean
        return torch.stack([F.relu(d), F.relu(-d)], -1).flatten(-2)

    def dec(self):
        return self.D

    def __call__(self, x):
        return x, self.encode(x)


def graph_masks(pre, post, n, rng, mode):
    """Decoder mask (n x M_FEAT): feature f anchored on neuron f % n, allowed on its neighbourhood."""
    if mode == "rewired":
        pre, post = pre.copy(), post.copy()
        E = set(zip(pre, post))
        for _ in range(200 * len(pre)):
            a, b = rng.choice(len(pre), 2, replace=False)
            u, v, x, y = pre[a], post[a], pre[b], post[b]
            if u == y or x == v or (u, y) in E or (x, v) in E:
                continue
            E -= {(u, v), (x, y)}; E |= {(u, y), (x, v)}
            post[a], post[b] = y, v
    nb = [{a} | set(pre[post == a]) | set(post[pre == a]) for a in range(n)]
    if mode == "randmask":
        nb = [{a} | set(rng.choice([j for j in range(n) if j != a], len(s) - 1, replace=False))
              for a, s in enumerate(nb)]
    mask = torch.zeros(n, M_FEAT)
    for f in range(M_FEAT):
        mask[list(nb[f % n]), f] = 1
    return mask, [len(s) for s in nb]


# ----------------------------------------------------------------------------- scoring
def class_means(Z, Y):
    return torch.stack([Z[Y == c].mean(0) for c in range(10)], 1)  # (units, 10)


def selectivity(P):
    p = P.clamp_min(0)
    p = p / p.sum(1, keepdim=True).clamp_min(1e-12)
    H = -(p * p.clamp_min(1e-12).log()).sum(1) / np.log(10)
    return 1 - H


def score(m, D, Xte, Yte, Hte, base_logits, lesion_effects, lesion_meta):
    """All metrics for one dictionary D (needs encode() and dec())."""
    n = m.n
    Hall = Hte.reshape(-1, n)
    with torch.no_grad():
        Zall = D.encode(Hall)
        rec = Zall @ D.dec().T + (D.b_dec if hasattr(D, "b_dec") else 0)
        if isinstance(D, NeuronDict):
            rec = Hall
        fvu = ((rec - Hall) ** 2).sum() / ((Hall - Hall.mean(0)) ** 2).sum()
        l0 = (Zall > 0).float().sum(-1).mean()

        def splice(t, h):
            z = D.encode(h)
            return h if isinstance(D, NeuronDict) else z @ D.dec().T + D.b_dec
        splice_acc = (run(m, Xte, hook=splice)[0].argmax(1) == Yte).float().mean()

        Zf = D.encode(Hte[:, -1])                       # final step
        Pm = class_means(Zf, Yte)                       # (units, 10)
        freq = (Zf > 0).float().mean(0)
        sel = selectivity(Pm)
        alive = freq > 1e-3
        w = freq * alive
        sel_w = float((sel * w).sum() / w.sum())

        # split: per neuron, selectivity of units loading on it vs the neuron's own (+/- parts)
        Dn = D.dec()                                    # (n, units)
        load = Dn ** 2
        nd = NeuronDict(Hte[:, -1].mean(0), n)
        Zn = nd.encode(Hte[:, -1]); Pn = class_means(Zn, Yte); fn = (Zn > 0).float().mean(0)
        seln = selectivity(Pn)
        splits = []
        for i in range(n):
            own = float((seln[2 * i:2 * i + 2] * fn[2 * i:2 * i + 2]).sum() / fn[2 * i:2 * i + 2].sum().clamp_min(1e-9))
            ww = load[i] * w
            if ww.sum() > 0:
                splits.append(float((sel * ww).sum() / ww.sum()) - own)
        split = float(np.mean(splits))

        # (2a) feature ablation at T_INT
        Zt = D.encode(Hte[:, T_INT])
        Pt = class_means(Zt, Yte)
        rs, ws = [], []
        for f in torch.where((Zt > 0).float().mean(0) > 0.01)[0].tolist():
            def ablate(t, h, f=f):
                if t != T_INT:
                    return h
                return h - D.encode(h)[:, f:f + 1] * Dn[:, f]
            dlog = (run(m, Xte, hook=ablate)[0] - base_logits).mean(0)
            dlog = dlog - dlog.mean()
            pred = -(Pt[f] - Pt[f].mean())
            if dlog.abs().sum() > 1e-6 and pred.abs().sum() > 1e-9:
                rs.append(stats.pearsonr(pred.numpy(), dlog.numpy())[0])
                ws.append(float((Zt[:, f] > 0).float().mean()))
        abl_r = float(np.average(rs, weights=ws)) if rs else float("nan")

        # (2b) lesion prediction, dictionary-only recipe
        prof = Pm * alive[:, None]                      # (units, 10), final-step digit profile
        rs_l, pred_tot, act_tot = [], [], []
        for (kind, i, share), actual in zip(lesion_meta, lesion_effects):
            pred = (load[i][:, None] * prof).sum(0) * share
            damage = -actual                            # accuracy loss per digit
            pred_tot.append(float(pred.sum())); act_tot.append(float(damage.mean()))
            if damage.abs().mean() > 0.005 and pred.std() > 0:
                rs_l.append(stats.pearsonr(pred.numpy(), damage.numpy())[0])
        lesion_r = float(np.mean(rs_l))
        lesion_rank = float(stats.spearmanr(pred_tot, act_tot)[0])
    return dict(fvu=float(fvu), l0=float(l0), splice_acc=float(splice_acc), selectivity=sel_w,
                split=split, ablation_r=abl_r, lesion_r=lesion_r, lesion_rank=lesion_rank,
                n_alive=int(alive.sum()), per_feature=dict(sel=sel[alive].tolist()))


# ----------------------------------------------------------------------------- main
def main(seed):
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    tr = datasets.MNIST("data/mnist", train=True, transform=tf)
    te = datasets.MNIST("data/mnist", train=False, transform=tf)
    rng = np.random.default_rng(seed)
    tri = rng.choice(60000, 20000, replace=False)
    Xtr = torch.stack([tr[i][0][0] for i in tri])
    Xte = torch.stack([te[i][0][0] for i in range(10000)]); Yte = te.targets

    m = load_subject(seed)
    n = m.n
    with torch.no_grad():
        _, Htr = run(m, Xtr)
        base_logits, Hte = run(m, Xte)
        assert torch.allclose(base_logits, m(Xte), atol=1e-4)
        base_acc_c = torch.stack([(base_logits.argmax(1) == Yte)[Yte == c].float().mean() for c in range(10)])
    Xs = Htr.reshape(-1, n)

    # lesions: 32 neurons silenced, 99 connections cut (shared by every dictionary)
    W0 = m.weight_matrix().detach()
    pre, post = m.pre.numpy(), m.post.numpy()
    absH = Hte.abs().mean((0, 1))
    lesion_meta, lesion_eff = [], []
    with torch.no_grad():
        for i in range(n):
            lg, _ = run(m, Xte, lesion=i)
            acc_c = torch.stack([(lg.argmax(1) == Yte)[Yte == c].float().mean() for c in range(10)])
            lesion_meta.append(("neuron", i, 1.0)); lesion_eff.append(acc_c - base_acc_c)
        for j, i in zip(pre, post):
            W = W0.clone(); W[i, j] = 0
            lg, _ = run(m, Xte, W=W)
            acc_c = torch.stack([(lg.argmax(1) == Yte)[Yte == c].float().mean() for c in range(10)])
            share = float(W0[i, j].abs() * absH[j] / (W0[i].abs() * absH).sum())
            lesion_meta.append(("edge", int(i), share)); lesion_eff.append(acc_c - base_acc_c)
    lesion_drop = [float(-e.mean()) for e in lesion_eff]

    results = []
    nd = NeuronDict(Hte[:, -1].mean(0), n)
    r = score(m, nd, Xte, Yte, Hte, base_logits, lesion_eff, lesion_meta)
    results.append(dict(dict_kind="neurons", k=None, sae_seed=None, **r))
    print("neurons", {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)

    for k in (4, 8):
        # lambda for the L1 SAE: pick the one whose L0 is closest to k (first SAE seed)
        lam_best, gap = None, 1e9
        for lam in (3e-3, 1e-2, 3e-2, 1e-1, 3e-1):
            s = train_sae(Xs, n, "l1", 0, l1=lam)
            l0 = float((s.encode(Xs[:20000]) > 0).float().sum(-1).mean())
            if abs(l0 - k) < gap:
                lam_best, gap = lam, abs(l0 - k)
        for sae_seed in range(3):
            srng = np.random.default_rng(100 * seed + sae_seed)
            variants = {"topk": dict(kind="topk", k=k), "l1": dict(kind="l1", l1=lam_best)}
            for mode in ("conn", "rewired", "randmask"):
                mask, _ = graph_masks(pre, post, n, srng, "conn" if mode == "conn" else mode)
                variants[mode] = dict(kind="topk", k=k, mask=mask)
            for name, kw in variants.items():
                sae = train_sae(Xs, n, seed=sae_seed, **{"kind": kw["kind"], "k": kw.get("k", 8),
                                                         "l1": kw.get("l1", 0.0), "mask": kw.get("mask")})
                r = score(m, sae, Xte, Yte, Hte, base_logits, lesion_eff, lesion_meta)
                results.append(dict(dict_kind=name, k=k, sae_seed=sae_seed, **r))
                print(f"k={k} {name:9s} s{sae_seed}",
                      {kk: round(v, 3) for kk, v in r.items() if isinstance(v, float)}, flush=True)
    json.dump(dict(subject_seed=seed, base_acc=float((base_logits.argmax(1) == Yte).float().mean()),
                   lesion_drop=lesion_drop, lesion_meta=lesion_meta, results=results),
              open(f"results_sae/subject_s{seed}.json", "w"))


if __name__ == "__main__":
    main(int(sys.argv[1]))

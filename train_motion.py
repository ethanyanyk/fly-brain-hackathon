"""Moving-edge direction task on a multi-column patch of the FlyWire right optic lobe.

Stimulus: a (slightly blurred) luminance edge sweeps across the patch. 16 classes =
{ON, OFF} x 8 directions 45 deg apart (each jittered +-15 deg). Speed, contrast, mean
luminance, start position and noise are random. Each column sees ONLY the luminance at its
own position, so direction can only be computed by comparing columns through the wiring.

Network: perceptron RNN  h_{t+1} = tanh(W h_t + b + g * L_col(t)),  one weight per connection.
Light enters the light-driven cells of each column (photoreceptors + L1-L3, which stand in for
FAFB's partly missing R1-6 -> L synapses) through one trainable gain per cell. Readout: linear
map of the time-averaged activity of the CENTRE column's 8 T4/T5 cells. Trained with BPTT.

Models
  patch            fly wiring, random init N(0, 1/fan_in)
  patch_conn       fly wiring, connectome init (sign x log(1+syn), per-neuron unit norm)
  patch_nointer    fly wiring with all between-column connections removed
  column_alone     the centre column only (one point of light: direction is unknowable)
  random_sparse    same cells/inputs/readout and # of connections, random placement
  random_degree    degree-preserving shuffle of the fly wiring
  random_degree_local  degree-preserving shuffle that keeps the number of between-column edges
  dense_matched    dense vanilla RNN fed the 6 column luminances, parameter-matched
"""
import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)
T_STEPS = 18
N_DIRS = 8          # directions, 45 deg apart -> 16 classes with ON/OFF
JITTER_DEG = 15     # +- uniform jitter around each direction
CONTRAST = (0.05, 0.3)
NOISE = 0.05
SPEED = (0.3, 0.9)  # column spacings per time step
N_CLASSES = 2 * N_DIRS
LIGHT_TYPES = {"R1-6", "R7", "R8", "L1", "L2", "L3"}
READOUT_TYPES = {f"T4{s}" for s in "abcd"} | {f"T5{s}" for s in "abcd"}


# ----------------------------------------------------------------------------- stimulus
def make_batch(n, colxy, gen):
    """Returns luminance (n, T, n_columns) in [0,1] and labels (n,)."""
    y = torch.randint(0, N_CLASSES, (n,), generator=gen)
    pol = (y // N_DIRS).float()  # 0 = ON, 1 = OFF
    theta = ((y % N_DIRS).float() * (2 * math.pi / N_DIRS)
             + (torch.rand(n, generator=gen) - 0.5) * math.radians(2 * JITTER_DEG))
    u = torch.stack([torch.cos(theta), torch.sin(theta)], 1)  # direction of motion
    proj = u @ colxy.T  # (n, C) position of each column along the motion axis
    v = SPEED[0] + (SPEED[1] - SPEED[0]) * torch.rand(n, 1, generator=gen)
    s0 = -1.6 - 0.8 * torch.rand(n, 1, generator=gen)  # edge starts before the patch
    t = torch.arange(T_STEPS).float()
    s = s0 + v * t  # (n, T) edge position
    behind = torch.sigmoid((s[:, :, None] - proj[:, None, :]) / 0.15)  # 1 = edge has passed
    mu = 0.3 + 0.4 * torch.rand(n, 1, 1, generator=gen)
    c = CONTRAST[0] + (CONTRAST[1] - CONTRAST[0]) * torch.rand(n, 1, 1, generator=gen)
    bright, dark = mu + c / 2, mu - c / 2
    on = pol[:, None, None] == 0
    lum = torch.where(on, dark + (bright - dark) * behind, bright - (bright - dark) * behind)
    lum = lum + NOISE * torch.randn(lum.shape, generator=gen)
    return lum, y


# ----------------------------------------------------------------------------- models
class SparseRNN(nn.Module):
    def __init__(self, n, pre, post, w0, light_cells, light_col, readout):
        super().__init__()
        self.n = n
        self.register_buffer("pre", torch.tensor(np.asarray(pre), dtype=torch.long))
        self.register_buffer("post", torch.tensor(np.asarray(post), dtype=torch.long))
        self.register_buffer("light", torch.tensor(np.asarray(light_cells), dtype=torch.long))
        self.register_buffer("light_col", torch.tensor(np.asarray(light_col), dtype=torch.long))
        self.register_buffer("readout_idx", torch.tensor(np.asarray(readout), dtype=torch.long))
        self.w = nn.Parameter(torch.as_tensor(np.asarray(w0), dtype=torch.float32))  # one per connection
        self.b = nn.Parameter(torch.zeros(n))
        self.gain = nn.Parameter(torch.randn(len(light_cells)))  # one per light-driven cell
        self.readout = nn.Linear(len(readout), N_CLASSES)

    def W(self):
        return torch.zeros(self.n, self.n, device=self.w.device).index_put((self.post, self.pre), self.w)

    def states(self, lum):  # lum: (B, T, C) -> (B, T, n)
        W = self.W()
        B = lum.shape[0]
        h = torch.zeros(B, self.n)
        x = (lum - 0.5)[:, :, self.light_col] * self.gain  # (B, T, n_light)
        out = []
        for t in range(lum.shape[1]):
            drive = (h @ W.T + self.b).index_add(1, self.light, x[:, t])
            h = torch.tanh(drive)
            out.append(h)
        return torch.stack(out, 1)

    def forward(self, lum):
        return self.readout(self.states(lum)[:, :, self.readout_idx].mean(1))


class DenseRNN(nn.Module):
    def __init__(self, H, C):
        super().__init__()
        self.H = H
        self.W = nn.Linear(H, H)
        self.U = nn.Linear(C, H, bias=False)
        self.readout = nn.Linear(H, N_CLASSES)

    def forward(self, lum):
        h = torch.zeros(lum.shape[0], self.H)
        acc = 0
        for t in range(lum.shape[1]):
            h = torch.tanh(self.W(h) + self.U(lum[:, t] - 0.5))
            acc = acc + h
        return self.readout(acc / lum.shape[1])


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def load_patch():
    neu = pd.read_csv("patch_neurons.csv")
    e = pd.read_csv("patch_edges.csv")
    idx = {r: i for i, r in enumerate(neu.root_id)}
    pre = e.pre_pt_root_id.map(idx).to_numpy()
    post = e.post_pt_root_id.map(idx).to_numpy()
    colxy = torch.tensor(neu.groupby("column")[["col_x", "col_y"]].first().to_numpy(), dtype=torch.float32)
    return neu, e, pre, post, colxy


def conn_init(syn, sign, post, n):
    w = sign * np.log1p(syn)
    for j in range(n):
        m = post == j
        if m.any():
            w[m] /= np.linalg.norm(w[m])
    return w


def rand_init(post, n, rng):
    fan = np.bincount(post, minlength=n)[post]
    return rng.standard_normal(len(post)) / np.sqrt(fan)


def degree_shuffle(pre, post, rng):
    rp, rq = pre.copy(), post.copy()
    E = set(zip(rp, rq))
    for _ in range(100 * len(rp)):
        a, b = rng.choice(len(rp), 2, replace=False)
        u, v, x, y = rp[a], rq[a], rp[b], rq[b]
        if u == y or x == v or (u, y) in E or (x, v) in E:
            continue
        E -= {(u, v), (x, y)}
        E |= {(u, y), (x, v)}
        rq[a], rq[b] = y, v
    return rp, rq


def degree_shuffle_local(pre, post, col, rng):
    """Degree-preserving shuffle that also keeps every edge within-column or between-column
    (so the amount of between-column wiring is unchanged)."""
    rp, rq = pre.copy(), post.copy()
    E = set(zip(rp, rq))
    for _ in range(200 * len(rp)):
        a, b = rng.choice(len(rp), 2, replace=False)
        u, v, x, y = rp[a], rq[a], rp[b], rq[b]
        if u == y or x == v or (u, y) in E or (x, v) in E:
            continue
        if (col[u] == col[v]) != (col[u] == col[y]) or (col[x] == col[y]) != (col[x] == col[v]):
            continue
        E -= {(u, v), (x, y)}
        E |= {(u, y), (x, v)}
        rq[a], rq[b] = y, v
    return rp, rq


def build(model, seed):
    neu, e, pre, post, colxy = load_patch()
    rng = np.random.default_rng(seed)
    n = len(neu)
    light = np.where(neu.cell_type.isin(LIGHT_TYPES))[0]
    col = neu.column.to_numpy()
    # read out ONLY the centre column's T4/T5: a readout pooled over columns would compare
    # columns itself (each column's mean activity encodes when the edge passed it)
    readout = np.where(neu.cell_type.isin(READOUT_TYPES) & (col == 0))[0]
    if model == "dense_matched":
        target = n_params(build("patch", seed)[0])
        C = len(colxy)
        H = min(range(4, 200), key=lambda h: abs(h * h + h + C * h + N_CLASSES * h + N_CLASSES - target))
        return DenseRNN(H, C), colxy, dict(n_neurons=H)
    if model == "column_alone":
        keep = np.where(col == 0)[0]
        remap = {o: i for i, o in enumerate(keep)}
        m_e = np.isin(pre, keep) & np.isin(post, keep)
        p2 = np.array([remap[x] for x in pre[m_e]]); q2 = np.array([remap[x] for x in post[m_e]])
        lt = np.array([remap[x] for x in light if x in remap])
        ro = np.array([remap[x] for x in readout if x in remap])
        m = SparseRNN(len(keep), p2, q2, rand_init(q2, len(keep), rng), lt, np.zeros(len(lt), int), ro)
        return m, colxy, dict(n_neurons=len(keep), n_connections=len(p2))
    if model == "patch_nointer":
        k = ~e.inter_column.to_numpy()
        pre, post = pre[k], post[k]
    if model == "random_sparse":
        allp = np.array([(i, j) for i in range(n) for j in range(n) if i != j])
        pick = allp[rng.choice(len(allp), len(pre), replace=False)]
        pre, post = pick[:, 0], pick[:, 1]
    if model == "random_degree":
        pre, post = degree_shuffle(pre, post, rng)
    if model == "random_degree_local":
        pre, post = degree_shuffle_local(pre, post, col, rng)
    if model == "patch_conn":
        w0 = conn_init(e.syn_count.to_numpy(float), e.sign.to_numpy(float), post, n)
    else:
        w0 = rand_init(post, n, rng)
    m = SparseRNN(n, pre, post, w0, light, col[light], readout)
    return m, colxy, dict(n_neurons=n, n_connections=len(pre), n_light=len(light), n_readout=len(readout))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--val", action="store_true", help="evaluate on a validation set (LR tuning)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    model, colxy, info = build(args.model, args.seed)
    info["params"] = n_params(model)
    print(args.model, info, flush=True)

    gtrain = torch.Generator().manual_seed(1000 + args.seed)
    Xev, Yev = make_batch(10000, colxy, torch.Generator().manual_seed(7 if args.val else 99))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps)

    def evaluate():
        model.eval()
        with torch.no_grad():
            acc = sum((model(Xev[i:i + 2500]).argmax(1) == Yev[i:i + 2500]).sum().item()
                      for i in range(0, len(Xev), 2500)) / len(Xev)
        model.train()
        return acc

    hist, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        x, y = make_batch(args.bs, colxy, gtrain)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == args.steps:
            acc = evaluate()
            hist.append(dict(step=step, loss=loss.item(), acc=acc))
            print(f"{args.model} s{args.seed} step {step} loss {loss.item():.3f} acc {acc:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    tag = "val_" if args.val else ""
    res = dict(model=args.model, seed=args.seed, lr=args.lr, steps=args.steps, **info,
               acc=hist[-1]["acc"], history=hist)
    json.dump(res, open(f"results_motion/{tag}lr{args.lr}_{args.model}_s{args.seed}.json"
                        if args.val else f"results_motion/{args.model}_s{args.seed}.json", "w"), indent=1)
    if not args.val and isinstance(model, SparseRNN):
        torch.save(model.state_dict(), f"results_motion/{args.model}_s{args.seed}.pt")


if __name__ == "__main__":
    main()

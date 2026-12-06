"""Train the 127-column optic-lobe patch (bigpatch_*.csv) on MNIST shown on the eye.

Each image is blurred slightly (optics) and sampled at the 127 column positions (column spacing =
1.8 pixels, so the patch spans the digit). The image is held for T_STEPS steps.
  h_{t+1} = tanh( sum over connections w * h_pre + b + gain * pixel(column) )   (light cells only)
One trainable weight per connection, initialised from the connectome (sign x log(1+synapses),
each neuron's input vector scaled to unit norm). Light enters R7, R8, L1, L2, L3. Readout: linear
map of the final state of the lobula / lobula-plate output cells. Trained with BPTT.
Usage: python big_mnist.py --seed 0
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
from torchvision import datasets, transforms

T_STEPS = 8
SCALE_PX = 1.8
LIGHT = {"R7", "R8", "L1", "L2", "L3"}
OUTPUT = {"Tm1", "Tm2", "Tm3", "Tm4", "Tm9", "Tm20", "Tm21", "T2", "T2a", "T3",
          "T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d"}


def load_graph():
    neu = pd.read_csv("bigpatch_neurons.csv")
    e = pd.read_csv("bigpatch_edges.csv")
    idx = {r: i for i, r in enumerate(neu.root_id)}
    pre = e.pre_pt_root_id.map(idx).to_numpy()
    post = e.post_pt_root_id.map(idx).to_numpy()
    return neu, e, pre, post


def eye_images(X28):
    """(N, 28, 28) normalised images -> (N, n_columns) samples at column positions."""
    neu = load_graph()[0]
    cols = neu.groupby("column_id")[["pos_x", "pos_y"]].first()
    gx = torch.tensor(cols.pos_x.to_numpy() * SCALE_PX / 13.5, dtype=torch.float32)
    gy = torch.tensor(-cols.pos_y.to_numpy() * SCALE_PX / 13.5, dtype=torch.float32)
    grid = torch.stack([gx, gy], -1)[None, None].expand(len(X28), 1, -1, 2)
    k = torch.exp(-torch.arange(-2, 3).float() ** 2 / (2 * 0.8 ** 2)); k = k / k.sum()
    img = F.conv2d(X28[:, None], (k[:, None] * k[None, :])[None, None], padding=2)
    out = F.grid_sample(img, grid, align_corners=False, padding_mode="border")
    return out[:, 0, 0], cols.index.to_numpy()


class EyeNet(nn.Module):
    def __init__(self, neu, pre, post, w0, col_ids):
        super().__init__()
        n = len(neu)
        self.n = n
        self.register_buffer("pre", torch.tensor(pre, dtype=torch.long))
        self.register_buffer("post", torch.tensor(post, dtype=torch.long))
        light = np.where(neu.type.isin(LIGHT))[0]
        colpos = {c: i for i, c in enumerate(col_ids)}
        self.register_buffer("light", torch.tensor(light, dtype=torch.long))
        self.register_buffer("light_col", torch.tensor([colpos[c] for c in neu.column_id.to_numpy()[light]]))
        self.register_buffer("outputs", torch.tensor(np.where(neu.type.isin(OUTPUT))[0], dtype=torch.long))
        self.w = nn.Parameter(torch.tensor(w0, dtype=torch.float32))   # one per connection
        self.b = nn.Parameter(torch.zeros(n))
        self.gain = nn.Parameter(torch.randn(len(light)))
        self.readout = nn.Linear(len(self.outputs), 10)

    def step(self, h, x, w=None):
        w = self.w if w is None else w
        msg = torch.zeros_like(h).index_add(1, self.post, h[:, self.pre] * w)
        return torch.tanh(msg + self.b + torch.zeros_like(h).index_add(1, self.light, x[:, self.light_col] * self.gain))

    def forward(self, x, hook=None, lesion=None, w=None, return_states=False):
        h = torch.zeros(x.shape[0], self.n, device=x.device)
        states = []
        for t in range(T_STEPS):
            h = self.step(h, x, w)
            if lesion is not None:
                h = h.clone(); h[:, lesion] = 0
            if hook is not None:
                h = hook(t, h)
            if return_states:
                states.append(h)
        logits = self.readout(h[:, self.outputs])
        return (logits, torch.stack(states, 1)) if return_states else logits


def build(seed=0):
    neu, e, pre, post = load_graph()
    w = e.sign.to_numpy(float) * np.log1p(e.syn_count.to_numpy(float))
    norm = np.sqrt(np.bincount(post, weights=w ** 2, minlength=len(neu)))
    w0 = w / norm[post]
    _, col_ids = eye_images(torch.zeros(1, 28, 28))
    torch.manual_seed(seed)
    return EyeNet(neu, pre, post, w0, col_ids)


def load_data():
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    tr = datasets.MNIST("data/mnist", train=True, transform=tf)
    te = datasets.MNIST("data/mnist", train=False, transform=tf)
    Xtr28 = torch.stack([tr[i][0][0] for i in range(len(tr))])
    Xte28 = torch.stack([te[i][0][0] for i in range(len(te))])
    return eye_images(Xtr28)[0], tr.targets, eye_images(Xte28)[0], te.targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    args = ap.parse_args()
    torch.set_num_threads(4)
    Xtr, Ytr, Xte, Yte = load_data()
    model = build(args.seed)
    print("params", sum(p.numel() for p in model.parameters()), "connections", len(model.w), flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    bs = 128
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * math.ceil(len(Xtr) / bs))
    t0 = time.time()
    hist = []
    for ep in range(args.epochs):
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), bs):
            b = perm[i:i + bs]
            loss = F.cross_entropy(model(Xtr[b]), Ytr[b])
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        with torch.no_grad():
            acc = sum((model(Xte[i:i + 2000]).argmax(1) == Yte[i:i + 2000]).sum().item()
                      for i in range(0, 10000, 2000)) / 10000
        hist.append(acc)
        print(f"seed {args.seed} epoch {ep + 1} loss {loss.item():.3f} test {acc:.4f} ({time.time() - t0:.0f}s)", flush=True)
    torch.save(model.state_dict(), f"results_big/eyenet_s{args.seed}.pt")
    json.dump(dict(seed=args.seed, test_acc=hist[-1], history=hist), open(f"results_big/eyenet_s{args.seed}.json", "w"))


if __name__ == "__main__":
    main()

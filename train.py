"""Train the FlyWire optic-lobe column as a recurrent ANN on row-sequential MNIST (BPTT),
and compare against parameter-matched standard ANNs.

Every recurrent net uses the same perceptron update:
    h_{t+1} = tanh( W h_t + U x_t + b )
where x_t is MNIST row t (28 pixels). After the 28 rows, `settle` extra steps with zero input
let the signal propagate to the deepest neurons. Loss = cross-entropy on a linear readout of
h_T. Gradients flow through all time steps (backprop through time).

Models
  column        W masked to the 99 connectome edges (one free weight per connection),
                input enters only via photoreceptors, readout only from lobula/lobula-plate
                output neurons. Initialised from synapse counts x NT sign.
  column_dale   same, but each weight's sign is fixed by the presynaptic neurotransmitter
  random_sparse same neurons / input / readout / weight values, but the 99 edges are placed
                uniformly at random (topology control)
  rnn_matched   dense vanilla RNN, hidden size chosen to match the column's parameter count
  rnn_32        dense vanilla RNN with the same number of neurons as the column (32)
  mlp_matched   feed-forward MLP on 7x7-pooled MNIST with matched parameter count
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

torch.set_num_threads(1)

INPUT_TYPES = {"R1-6", "R7", "R8"}
OUTPUT_NEUROPILS = {"LO_R", "LOP_R"}


def load_column():
    neurons = pd.read_csv("column_neurons.csv")
    edges = pd.read_csv("column_edges.csv")
    idx = {r: i for i, r in enumerate(neurons.root_id)}
    n = len(neurons)
    pre = edges.pre_pt_root_id.map(idx).to_numpy()
    post = edges.post_pt_root_id.map(idx).to_numpy()
    syn = edges.syn_count.to_numpy(float)
    sign = edges.sign.to_numpy(float)
    inputs = np.where(neurons.cell_type.isin(INPUT_TYPES))[0]
    outputs = np.where(neurons.out_neuropils.fillna("").map(
        lambda s: bool(set(s.split(",")) & OUTPUT_NEUROPILS)))[0]
    return neurons, n, pre, post, syn, sign, inputs, outputs


def depth_from(inputs, pre, post, n):
    """Shortest synaptic path length from any input neuron (BFS)."""
    d = np.full(n, np.inf)
    d[inputs] = 0
    frontier = list(inputs)
    while frontier:
        nxt = []
        for u in frontier:
            for v in post[pre == u]:
                if d[v] == np.inf:
                    d[v] = d[u] + 1
                    nxt.append(v)
        frontier = nxt
    return d


class SparseRNN(nn.Module):
    """Perceptron RNN whose recurrent matrix has exactly one parameter per listed edge."""

    def __init__(self, n, pre, post, w0, inputs, outputs, settle, dale_sign=None):
        super().__init__()
        self.n, self.settle = n, settle
        self.register_buffer("pre", torch.tensor(np.asarray(pre), dtype=torch.long))
        self.register_buffer("post", torch.as_tensor(post, dtype=torch.long))
        self.register_buffer("inputs", torch.as_tensor(inputs, dtype=torch.long))
        self.register_buffer("outputs", torch.as_tensor(outputs, dtype=torch.long))
        self.dale = dale_sign is not None
        if self.dale:
            self.register_buffer("sgn", torch.as_tensor(dale_sign, dtype=torch.float32))
            mag = torch.as_tensor(np.abs(w0), dtype=torch.float32).clamp_min(1e-3)
            self.w = nn.Parameter(torch.log(torch.expm1(mag)))  # softplus^-1
        else:
            self.w = nn.Parameter(torch.as_tensor(w0, dtype=torch.float32))  # one per edge
        self.b = nn.Parameter(torch.zeros(n))
        self.U = nn.Linear(28, len(inputs), bias=False)  # pixels -> photoreceptors
        nn.init.normal_(self.U.weight, 0, 1 / math.sqrt(28))
        self.readout = nn.Linear(len(outputs), 10)

    def weight_matrix(self):
        w = self.sgn * F.softplus(self.w) if self.dale else self.w
        W = torch.zeros(self.n, self.n, device=w.device)
        return W.index_put((self.post, self.pre), w)  # W[post, pre]

    def forward(self, x):  # x: (B, 28, 28)
        B = x.shape[0]
        W = self.weight_matrix()
        h = torch.zeros(B, self.n, device=x.device)
        zero = torch.zeros(B, 28, device=x.device)
        for t in range(28 + self.settle):
            xt = x[:, t] if t < 28 else zero
            drive = h @ W.T + self.b
            drive = drive.index_add(1, self.inputs, self.U(xt))
            h = torch.tanh(drive)
        return self.readout(h[:, self.outputs])


class DenseRNN(nn.Module):
    def __init__(self, H, settle):
        super().__init__()
        self.H, self.settle = H, settle
        self.W = nn.Linear(H, H)  # recurrent weights + bias
        self.U = nn.Linear(28, H, bias=False)
        self.readout = nn.Linear(H, 10)
        bound = 1 / math.sqrt(H)
        nn.init.uniform_(self.W.weight, -bound, bound)

    def forward(self, x):
        B = x.shape[0]
        h = torch.zeros(B, self.H, device=x.device)
        zero = torch.zeros(B, 28, device=x.device)
        for t in range(28 + self.settle):
            xt = x[:, t] if t < 28 else zero
            h = torch.tanh(self.W(h) + self.U(xt))
        return self.readout(h)


class MLP(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(49, h), nn.Tanh(), nn.Linear(h, 10))

    def forward(self, x):
        return self.net(F.avg_pool2d(x.unsqueeze(1), 4))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def init_weights(syn, sign, post, n):
    """Connectome init: sign x log(1+synapses), each neuron's incoming vector scaled to norm 1."""
    w = sign * np.log1p(syn)
    for j in range(n):
        m = post == j
        if m.any():
            w[m] /= np.linalg.norm(w[m])
    return w


def random_init_(m, seed):
    """Topology-agnostic init: w ~ N(0, 1/fan_in), fan_in = the postsynaptic neuron's in-degree."""
    g = torch.Generator().manual_seed(10_000 + seed)
    fan_in = torch.bincount(m.post, minlength=m.n).float()[m.post]
    with torch.no_grad():
        m.w.copy_(torch.randn(len(m.post), generator=g) / fan_in.sqrt())


def build(model, seed):
    neurons, n, pre, post, syn, sign, inputs, outputs = load_column()
    depth = depth_from(inputs, pre, post, n)
    settle = int(np.nanmax(depth[np.isfinite(depth)]))  # let input reach the deepest neuron
    w0 = init_weights(syn, sign, post, n)
    rng = np.random.default_rng(seed)
    if model == "column":
        m = SparseRNN(n, pre, post, w0, inputs, outputs, settle)
    elif model == "column_dale":
        m = SparseRNN(n, pre, post, w0, inputs, outputs, settle, dale_sign=sign)
    elif model == "random_sparse":
        allpairs = [(i, j) for i in range(n) for j in range(n) if i != j]
        pick = rng.choice(len(allpairs), size=len(pre), replace=False)
        rp = np.array([allpairs[k][0] for k in pick])
        rq = np.array([allpairs[k][1] for k in pick])
        m = SparseRNN(n, rp, rq, rng.permutation(w0), inputs, outputs, settle)
    elif model == "random_internal":
        # keep the fly's photoreceptor out-edges, randomise every other edge
        keep = np.isin(pre, inputs)
        taken = set(zip(pre[keep], post[keep]))
        allpairs = [(i, j) for i in range(n) for j in range(n)
                    if i != j and i not in set(inputs) and (i, j) not in taken]
        pick = rng.choice(len(allpairs), size=int((~keep).sum()), replace=False)
        rp = np.concatenate([pre[keep], [allpairs[k][0] for k in pick]]).astype(int)
        rq = np.concatenate([post[keep], [allpairs[k][1] for k in pick]]).astype(int)
        w = np.concatenate([w0[keep], rng.permutation(w0[~keep])])
        m = SparseRNN(n, rp, rq, w, inputs, outputs, settle)
    elif model == "random_degree":
        # degree-preserving shuffle: every neuron keeps its in- and out-degree
        # (so the same sinks/sources), but partners are randomised by double-edge swaps
        rp, rq = pre.copy(), post.copy()
        E = set(zip(rp, rq))
        for _ in range(200 * len(rp)):
            a, b = rng.choice(len(rp), 2, replace=False)
            u, v, x, y = rp[a], rq[a], rp[b], rq[b]
            if u == y or x == v or (u, y) in E or (x, v) in E:
                continue
            E -= {(u, v), (x, y)}; E |= {(u, y), (x, v)}
            rq[a], rq[b] = y, v
        m = SparseRNN(n, rp, rq, rng.permutation(w0), inputs, outputs, settle)
    elif model == "column_randinit":
        # fly topology, but weights initialised like the random controls (permuted magnitudes/signs)
        m = SparseRNN(n, pre, post, rng.permutation(w0), inputs, outputs, settle)
    elif model == "column_dense":
        # every neuron connected to every neuron (incl. self): a plain 32-unit RNN, but input
        # only into the photoreceptors and readout only from the lobula/lobula-plate cells
        rp, rq = np.meshgrid(np.arange(n), np.arange(n))
        rp, rq = rp.ravel(), rq.ravel()
        w = rng.uniform(-1, 1, n * n) / math.sqrt(n)  # PyTorch's default RNN init
        m = SparseRNN(n, rp, rq, w, inputs, outputs, settle)
    elif model == "column_lamina_in":
        # pixels drive the lamina monopolar cells L1-L5 instead of the (incomplete) photoreceptors
        lam = np.where(neurons.cell_type.isin(["L1", "L2", "L3", "L4", "L5"]))[0]
        settle = int(np.nanmax(np.where(np.isfinite(d := depth_from(lam, pre, post, n)), d, np.nan)))
        m = SparseRNN(n, pre, post, w0, lam, outputs, settle)
        depth = d
    else:
        col = SparseRNN(n, pre, post, w0, inputs, outputs, settle)
        target = n_params(col)
        if model == "rnn_matched":
            H = min(range(1, 64), key=lambda h: abs(h * h + h * 39 + 10 - target))
            m = DenseRNN(H, settle)
        elif model == "rnn_32":
            m = DenseRNN(n, settle)
        elif model == "mlp_matched":
            h = min(range(1, 64), key=lambda h: abs(60 * h + 10 - target))
            m = MLP(h)
    if isinstance(m, SparseRNN):
        info = dict(n_neurons=n, n_recurrent_weights=len(m.pre), settle_steps=m.settle,
                    n_inputs=len(m.inputs), n_outputs=len(m.outputs),
                    unreachable_from_input=int(np.isinf(depth).sum()))
    elif isinstance(m, DenseRNN):
        info = dict(n_neurons=m.H, n_recurrent_weights=m.H * m.H, settle_steps=settle)
    else:
        info = dict(n_hidden=m.net[1].out_features)
    return m, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--val", action="store_true",
                    help="hold out the last 5k training images and report on them (LR tuning)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--init", default="default", choices=["default", "random"],
                    help="random: re-initialise sparse recurrent weights as N(0, 1/fan_in)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    tr = datasets.MNIST("data/mnist", train=True, download=True, transform=tf)
    te = datasets.MNIST("data/mnist", train=False, download=True, transform=tf)
    Xtr = torch.stack([tr[i][0][0] for i in range(len(tr))]); Ytr = tr.targets
    Xte = torch.stack([te[i][0][0] for i in range(len(te))]); Yte = te.targets
    if args.val:  # never touch the test set while tuning
        Xtr, Ytr, Xte, Yte = Xtr[:55000], Ytr[:55000], Xtr[55000:], Ytr[55000:]

    model, info = build(args.model, args.seed)
    if args.init == "random":
        assert isinstance(model, SparseRNN) and not model.dale
        random_init_(model, args.seed)
        args.model += "@randinit"
    info["params"] = n_params(model)
    print(args.model, info, flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps = args.epochs * math.ceil(len(Xtr) / args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps)

    def evaluate(X, Y):
        model.eval()
        with torch.no_grad():
            correct = sum((model(X[i:i + 2000]).argmax(1) == Y[i:i + 2000]).sum().item()
                          for i in range(0, len(X), 2000))
        model.train()
        return correct / len(X)

    hist = []
    t0 = time.time()
    for ep in range(args.epochs):
        perm = torch.randperm(len(Xtr))
        tot = 0.0
        for i in range(0, len(Xtr), args.bs):
            b = perm[i:i + args.bs]
            loss = F.cross_entropy(model(Xtr[b]), Ytr[b])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        acc = evaluate(Xte, Yte)
        hist.append(dict(epoch=ep + 1, train_loss=tot / len(Xtr), test_acc=acc))
        print(f"{args.model} s{args.seed} ep{ep + 1} loss {tot / len(Xtr):.4f} "
              f"test {acc:.4f} ({time.time() - t0:.0f}s)", flush=True)

    res = dict(model=args.model, seed=args.seed, lr=args.lr, epochs=args.epochs, val=args.val, **info, train_acc=evaluate(Xtr, Ytr),
               test_acc=hist[-1]["test_acc"], history=hist)
    json.dump(res, open(f"results/{args.tag}{args.model}_s{args.seed}.json", "w"), indent=1)
    if isinstance(model, SparseRNN):
        torch.save(model.state_dict(), f"results/{args.model}_s{args.seed}.pt")


if __name__ == "__main__":
    main()

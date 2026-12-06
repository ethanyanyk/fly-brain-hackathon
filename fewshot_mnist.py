"""Few-shot MNIST: 10 training images per class (100 total), row-sequential, BPTT.

Same models as train.py, plus "frozen" variants where the recurrent weights are fixed and only
the input projection, biases and readout train. Protocol (identical for every model):
  - 5 seeds; seed s draws its own 100-image subset (10/class) from the first 55k training images
    and its own initialisation; every model sees the same 5 subsets
  - full-batch Adam with a cosine schedule, 1500 steps, gradient clip 1.0
  - validation: a fixed 1,000 images from the last 5k training images, checked every 50 steps;
    the checkpoint with the best validation accuracy is scored on the 10k test set
  - the learning rate is chosen per model from {3e-3, 1e-2, 3e-2} by mean validation accuracy
Usage: python fewshot_mnist.py --model column --lr 0.01 --seed 0
"""
import argparse
import copy
import json

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms

import train as T

torch.set_num_threads(1)
STEPS, EVAL_EVERY, PER_CLASS = 1500, 50, 10

FROZEN = {"column_frozen": "column", "random_sparse_frozen": "random_sparse",
          "random_degree_frozen": "random_degree"}


def build(name, seed):
    if name in FROZEN:  # connectome weights (or the same values on shuffled edges), fixed
        m, info = T.build(FROZEN[name], seed)
        m.w.requires_grad_(False)
        return m
    if name.endswith("@randinit"):
        m, info = T.build(name.split("@")[0], seed)
        T.random_init_(m, seed)
        return m
    if name == "rnn_7":  # dense RNN with ~the frozen models' trainable-parameter count
        return T.DenseRNN(7, 3)
    if name == "mlp_5":
        return T.MLP(5)
    return T.build(name, seed)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-2)
    args = ap.parse_args()

    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    tr = datasets.MNIST("data/mnist", train=True, transform=tf)
    te = datasets.MNIST("data/mnist", train=False, transform=tf)
    ytr_all = tr.targets.numpy()
    rng = np.random.default_rng(args.seed)
    idx = np.concatenate([rng.choice(np.where(ytr_all[:55000] == c)[0], PER_CLASS, replace=False)
                          for c in range(10)])
    vidx = np.random.default_rng(12345).choice(np.arange(55000, 60000), 1000, replace=False)
    X = torch.stack([tr[i][0][0] for i in idx]); Y = tr.targets[idx]
    Xv = torch.stack([tr[i][0][0] for i in vidx]); Yv = tr.targets[vidx]
    Xt = torch.stack([te[i][0][0] for i in range(len(te))]); Yt = te.targets

    torch.manual_seed(args.seed)
    model = build(args.model, args.seed)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)

    def acc(Xe, Ye):
        model.eval()
        with torch.no_grad():
            a = sum((model(Xe[i:i + 2000]).argmax(1) == Ye[i:i + 2000]).sum().item()
                    for i in range(0, len(Xe), 2000)) / len(Xe)
        model.train()
        return a

    best = (-1, 0, None)
    curve = []
    for step in range(1, STEPS + 1):
        loss = F.cross_entropy(model(X), Y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % EVAL_EVERY == 0:
            v = acc(Xv, Yv)
            curve.append((step, loss.item(), v))
            if v > best[0]:
                best = (v, step, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    res = dict(model=args.model, seed=args.seed, lr=args.lr, trainable_params=trainable,
               total_params=total, best_val=best[0], best_step=best[1],
               train_acc=acc(X, Y), test_acc=acc(Xt, Yt), curve=curve)
    json.dump(res, open(f"results_fewshot/{args.model}_lr{args.lr}_s{args.seed}.json", "w"))
    print(f"{args.model} s{args.seed} lr{args.lr} val {best[0]:.3f}@{best[1]} test {res['test_acc']:.4f}")


if __name__ == "__main__":
    main()

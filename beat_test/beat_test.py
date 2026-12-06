"""Regular-beat camera test: the detector reports only every Nth frame (power saving), with noise.

From the flybrain folder:   uv run python <path>/beat_test/beat_test.py
Simulation only. Compares the fly circuit with simple rules, shuffled and random wirings, and a
small trained recurrent neural network (8 hidden units, trained by evolution strategies).
"""
import csv, math, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "noise_sweep"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "param_map"))
from noise_sweep import Fly, Simple, World, benchmark_set, training_set, tune_fly, idle_turn
from param_map import with_memory, SIMPLE_K, MEM_K

SEEDS = (11, 12, 13)
H = 8  # hidden units of the trained network


def beat(eps, every, noise_deg, seed):
    """Keep one frame in `every` (random phase per episode), add Gaussian bearing noise."""
    rng = np.random.default_rng(seed)
    out = []
    for e in eps:
        F = len(e.noise)
        drop = (np.arange(F) + rng.integers(every)) % every != 0 if every > 1 else rng.random(F) < 0.05
        out.append(replace(e, noise=np.radians(noise_deg) * rng.standard_normal(F), drop=drop))
    return out


class RNN:
    """h = tanh(W h + U [bearing, seen] + b); out = 3 v.h. Like the fly circuit it is
    mirror-averaged: a second copy sees the mirrored bearing and turn = 0.5 (out - out_mirror),
    so it is left/right symmetric and cannot turn when nothing is seen. Columns can use
    different parameter sets (population training): column b uses set b // E."""
    n = H * H + 2 * H + H + H

    def __init__(self, theta, E=None):
        th = np.atleast_2d(theta)
        self.P, self.E = len(th), E
        i = 0
        def take(k, shape):
            nonlocal i
            v = th[:, i:i + k].reshape((self.P,) + shape); i += k
            return v
        self.W, self.U = take(H * H, (H, H)), take(2 * H, (H, 2))
        self.b, self.v = take(H, (H,)), take(H, (H,))

    def _cols(self, x):
        return x if self.P == 1 else np.repeat(x, self.E, axis=0)

    def reset(self, B):
        self.h, self.hm = np.zeros((B, H)), np.zeros((B, H))
        self.Wc, self.Uc, self.bc, self.vc = (self._cols(x) for x in (self.W, self.U, self.b, self.v))

    def _one(self, h, meas, seen):
        x = np.stack([np.where(seen, meas, 0.0) * 3.0, seen.astype(float)], 1)
        if self.P == 1:
            h = np.tanh(h @ self.Wc[0].T + x @ self.Uc[0].T + self.bc[0])
            return h, 3.0 * h @ self.vc[0]
        h = np.tanh(np.einsum("bij,bj->bi", self.Wc, h) + np.einsum("bij,bj->bi", self.Uc, x) + self.bc)
        return h, 3.0 * np.einsum("bi,bi->b", self.vc, h)

    def step(self, meas, seen, dt):
        self.h, a = self._one(self.h, meas, seen)
        self.hm, b = self._one(self.hm, -meas, seen)
        return 0.5 * (a - b)


def train_rnn(eps, gens=250, pop=40, sigma=0.08, lr=0.04, seed=0, log=""):
    """Evolution strategies (antithetic), loss = mean |bearing error| + idle turn, like the kit."""
    rng = np.random.default_rng(seed)
    theta = rng.normal(0, 0.3, RNN.n)
    E = len(eps)
    world = World(eps * pop)
    w = world.exists & world.valid
    best = (1e9, theta)
    for g in range(gens):
        eps_ = rng.standard_normal((pop // 2, RNN.n)); eps_ = np.concatenate([eps_, -eps_])
        model = RNN(theta + sigma * eps_, E)
        az = world.run(model, trace=True)["az"]
        err = np.abs(np.degrees(az)) * w
        per = err.sum(0).reshape(pop, E).sum(1) / w.sum(0).reshape(pop, E).sum(1)
        loss = per
        z = (loss - loss.mean()) / (loss.std() + 1e-9)
        theta = theta - lr * (z @ eps_) / (pop * sigma)
        if g % 10 == 9 or g == gens - 1:
            m = RNN(theta)
            full = World(eps).run(m)["mae_deg"] + idle_turn(m)
            if full < best[0]:
                best = (full, theta.copy())
            print(f"  {log} gen {g + 1}: training loss {full:.1f}", flush=True)
    return RNN(best[1])


def per_episode(world, model):
    az = world.run(model, trace=True)["az"]
    w = world.exists & world.valid
    return (np.abs(np.degrees(az)) * w).sum(0), w.sum(0)


def main():
    t0 = time.time()
    train = training_set()
    print("training network on a normal camera...", flush=True)
    rnn_normal = train_rnn(train, log="normal")
    print("training network on the bad camera (1 in 5, 10 deg)...", flush=True)
    rnn_bad = train_rnn(beat(train, 5, 10, 99), seed=1, log="bad")
    print(f"tuning random wirings... ({time.time() - t0:.0f}s)", flush=True)
    tw = World(train)
    rand = [tune_fly("random", s, tw) for s in range(3)]
    ctrl = {
        "fly": Fly(),
        "simple": Simple(SIMPLE_K),
        "simple+memory": with_memory(Simple)(MEM_K),
        "net (trained normal)": rnn_normal,
        "net (trained on bad camera)": rnn_bad,
        **{f"shuffled{s}": Fly("rewired", s, g) for s, g in ((0, -18512), (1, 14221), (2, -8973))},
        **{f"random{s}": m for s, m in enumerate(rand)},
    }
    bench = benchmark_set(); rng = np.random.default_rng(0)
    rows = []
    for every, noise in [(1, 2), (3, 10), (5, 10), (3, 20), (5, 20)]:
        world = World([e for s in SEEDS for e in beat(bench, every, noise, s)])
        S = {k: per_episode(world, m) for k, m in ctrl.items()}
        n = S["fly"][1]
        row = {"camera": "normal (5% random loss, 2 deg)" if every == 1 else f"1 in {every} frames, {noise} deg"}
        for k, (s, _) in S.items():
            row[k] = s.sum() / n.sum()
        row["shuffled (mean of 3)"] = np.mean([row[f"shuffled{s}"] for s in range(3)])
        row["random (mean of 3)"] = np.mean([row[f"random{s}"] for s in range(3)])
        for k in ("simple", "simple+memory", "net (trained normal)", "net (trained on bad camera)"):
            idx = rng.integers(0, len(n), (2000, len(n)))
            boot = (S["fly"][0][idx].sum(1) - S[k][0][idx].sum(1)) / n[idx].sum(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            row[f"fly - {k}"] = f"{row['fly'] - row[k]:+.1f} [{lo:+.1f}, {hi:+.1f}]"
        rows.append(row)
        print(f"{row['camera']}: " + "  ".join(f"{k} {row[k]:.1f}" for k in
              ("fly", "simple", "simple+memory", "net (trained normal)", "net (trained on bad camera)",
               "shuffled (mean of 3)", "random (mean of 3)")) + f"  ({time.time() - t0:.0f}s)", flush=True)
        with open("beat_results.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, rows[0].keys()); wr.writeheader(); wr.writerows(rows)


if __name__ == "__main__":
    main()

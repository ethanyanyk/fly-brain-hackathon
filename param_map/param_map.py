"""Parameter maps: where does the fly circuit beat the simple rule?  (simulation only)

From the flybrain folder:   uv run python <path>/param_map/param_map.py A   (or B)

Map A: share of frames lost x random camera noise.
Map B: share of frames lost x average length of each gap (bursty losses, like a target
       passing behind something). "independent" = each frame lost at random on its own.
       Cells where that gap length can't produce that share of lost frames are left blank.
Every controller keeps the gain it was tuned to at normal conditions. Each cell uses the
kit's 114 benchmark episodes x 3 camera seeds = 342 runs; 95% intervals come from
resampling episodes (paired: every controller sees the same runs).
"""
import csv, math, sys, time
from dataclasses import replace
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "noise_sweep"))  # repo layout
from noise_sweep import Fly, Simple, World, benchmark_set

SEEDS = (11, 12, 13)
LOSS = (5, 20, 40, 60, 80)                # % of frames lost
NOISE = (2, 10, 20, 30)                   # deg
GAP = (None, 0.3, 0.5, 1.0, 2.0)          # s, average gap length (None = independent)
SIMPLE_K, MEM_K, HOLD = 6.086439774215445, 5.75, 1.0   # from the kit / memory_check.py
SHUFFLES = ((0, -18512), (1, 14221), (2, -8973))      # (seed, re-tuned gain) from noise_sweep.py


def with_memory(base, hold=HOLD):
    class Memory(base):
        def reset(self, B):
            super().reset(B); self.last, self.age = np.zeros(B), np.full(B, 1e9)
        def step(self, meas, seen, dt):
            out = super().step(meas, seen, dt)
            self.age = np.where(seen, 0.0, self.age + dt)
            self.last = np.where(seen, out, np.where(self.age <= hold + 1e-9, self.last, 0.0))
            return self.last.copy()
    return Memory


CONTROLLERS = {
    "fly": lambda: Fly(),
    "simple": lambda: Simple(SIMPLE_K),
    "fly+memory": lambda: with_memory(Fly)(),
    "simple+memory": lambda: with_memory(Simple)(MEM_K),
    **{f"shuffled{s}": (lambda s=s, g=g: Fly("rewired", s, g)) for s, g in SHUFFLES},
}


def camera(eps, loss, noise_deg, gap_s, seed):
    """Same target paths; new noise and bursty frame losses (two-state Markov chain whose
    lost share is `loss` and whose average gap lasts `gap_s`)."""
    rng = np.random.default_rng(seed)
    out = []
    for e in eps:
        F = len(e.noise)
        if gap_s is None:                                     # independent losses
            a, b = loss, 1 - loss
        else:
            b = 1.0 / (gap_s * e.rig.rate_hz)                 # chance a gap ends each frame
            a = loss * b / (1 - loss)                         # chance a gap starts
            if b > 1 or a > 1:
                return None                                   # impossible combination
        u = rng.random(F); drop = np.zeros(F, bool)
        drop[0] = rng.random() < loss
        for i in range(1, F):
            drop[i] = (u[i] < a) if not drop[i - 1] else (u[i] >= b)
        out.append(replace(e, noise=np.radians(noise_deg) * rng.standard_normal(F), drop=drop))
    return out


def per_episode(world, model):
    """Error sum (deg*steps) and step count per episode, so cells can be resampled."""
    res = world.run(model, trace=True)
    err = np.abs(np.degrees(res["az"])); w = world.exists & world.valid
    return (err * w).sum(0), w.sum(0)


def compare(s1, s2, n, rng, reps=2000):
    """Difference in time-weighted mean error (s1 - s2) with a 95% episode bootstrap."""
    d = s1.sum() / n.sum() - s2.sum() / n.sum()
    idx = rng.integers(0, len(n), (reps, len(n)))
    boot = (s1[idx].sum(1) - s2[idx].sum(1)) / n[idx].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return d, lo, hi


def main():
    t0 = time.time(); bench = benchmark_set(); rng = np.random.default_rng(0)
    which = sys.argv[1] if len(sys.argv) > 1 else "AB"
    cells = [("A", L, N, None) for N in NOISE for L in LOSS if "A" in which] + \
            [("B", L, 2, G) for G in GAP for L in LOSS if "B" in which]
    rows = []
    for mp, L, N, G in cells:
        cams = [camera(bench, L / 100, N, G, s) for s in SEEDS]
        if cams[0] is None:
            continue
        eps = [e for c in cams for e in c]
        world = World(eps)
        S = {k: per_episode(world, f()) for k, f in CONTROLLERS.items()}
        n = S["fly"][1]
        row = dict(map=mp, loss_pct=L, noise_deg=N, gap_s="independent" if G is None else G)
        for k, (s, _) in S.items():
            row[k] = s.sum() / n.sum()
        row["shuffled_mean"] = np.mean([row[f"shuffled{s}"] for s, _ in SHUFFLES])
        for a, b in (("fly", "simple"), ("fly", "simple+memory"), ("fly+memory", "simple+memory")):
            d, lo, hi = compare(S[a][0], S[b][0], n, rng)
            row[f"{a} - {b}"], row[f"{a} - {b} lo"], row[f"{a} - {b} hi"] = d, lo, hi
        rows.append(row)
        print(f"{mp} loss {L}% noise {N} gap {G}: fly {row['fly']:.1f} simple {row['simple']:.1f} "
              f"simple+mem {row['simple+memory']:.1f} fly+mem {row['fly+memory']:.1f} "
              f"shuffled {row['shuffled_mean']:.1f}  ({time.time() - t0:.0f}s)", flush=True)
        with open(f"param_map_{which}.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, rows[0].keys()); wr.writeheader(); wr.writerows(rows)


if __name__ == "__main__":
    main()

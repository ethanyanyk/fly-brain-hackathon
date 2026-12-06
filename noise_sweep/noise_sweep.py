"""Camera noise / shake / dropped-frame sweep for the fly pursuit circuit (simulation only).

Run from the flybrain folder:   uv run python noise_sweep.py

Every controller is tuned on the kit's training episodes at its normal noise level, then
tested, unchanged, on the kit's 114 benchmark episodes under harsher cameras.
"""
import csv, math, time
from dataclasses import replace
import numpy as np
from flybrain_models.pursuit import (AROUSAL_THETA, DT_SUB, LC10A_INPUT, SIGMA_RF, TAU,
                                     ProportionalSteer, PursuitCircuit, load_params)
from flybrain_models.pursuit_tasks import (WORLD_SUBSTEPS, benchmark_set, run_episode,
                                           training_set)

REWIRED_SEEDS = range(10)
NOISE_SEEDS = (11, 12, 13)
SHAKE_TAU = 0.2  # s, how quickly the camera wobble changes (assumed)


# ---------- many episodes at once (same maths as the kit's run_episode) ----------
class World:
    def __init__(self, eps):
        self.rig = eps[0].rig
        self.eps = eps
        n = max(len(e.t) for e in eps)
        B = len(eps)
        self.theta = np.zeros((n, B)); self.exists = np.zeros((n, B), bool)
        self.valid = np.zeros((n, B), bool)
        frames = n // WORLD_SUBSTEPS + 1
        self.noise = np.zeros((frames, B)); self.drop = np.zeros((frames, B), bool)
        for b, e in enumerate(eps):
            m = len(e.t)
            self.theta[:m, b] = e.theta; self.exists[:m, b] = e.exists; self.valid[:m, b] = True
            self.noise[:len(e.noise), b] = e.noise; self.drop[:len(e.drop), b] = e.drop
        self.fov = np.array([math.radians(e.rig.fov_half_deg) for e in eps])

    def run(self, model, trace=False):
        rig = self.rig
        n, B = self.theta.shape
        dt = rig.world_dt; dtf = dt * WORLD_SUBSTEPS
        delay = round(rig.delay_s / dt); vmax = math.radians(rig.max_turn_deg_s)
        lag = 1.0 - math.exp(-dt / rig.lag_s)
        model.reset(B)
        h = np.zeros(B); rate = np.zeros(B); c = np.zeros(B)
        az = np.zeros((n, B))
        for i in range(n):
            az[i] = (self.theta[i] - h + math.pi) % (2 * math.pi) - math.pi
            if i % WORLD_SUBSTEPS == 0:
                k = i // WORLD_SUBSTEPS; j = i - delay
                if j >= 0:
                    seen = self.exists[j] & (np.abs(az[j]) <= self.fov) & ~self.drop[k]
                    meas = az[j] + self.noise[k]
                else:
                    seen = np.zeros(B, bool); meas = np.zeros(B)
                c = np.clip(model.step(meas, seen, dtf), -vmax, vmax)
            rate += lag * (c - rate)
            h += rate * dt
        w = self.exists & self.valid
        err = np.abs(np.degrees(az))
        out = {"mae_deg": float(err[w].mean()), "within10": float((err[w] <= 10).mean())}
        if trace:
            out["az"] = az
        return out


class Fly:
    """Batched PursuitCircuit (mirror-averaged). Weights come from the kit's own class."""
    def __init__(self, variant="connectome", seed=0, k_out=None):
        m = PursuitCircuit.from_pack(variant=variant, seed=seed)
        self.m, self.k = m, (m.k_out if k_out is None else k_out)

    def reset(self, B):
        N = self.m.n_neurons
        self.B = B
        self.r = np.zeros((N, 2 * B)); self.r[self.m._dn] = 1.0

    def step(self, meas, seen, dt):
        m, B = self.m, self.B
        az = np.concatenate([meas, -meas]); vis = np.concatenate([seen, seen])
        ext = np.repeat(m._bias[:, None], 2 * B, axis=1)
        d = (m._rf[:, None] - az[None, :] + math.pi) % (2 * math.pi) - math.pi
        ext[m._lc_in] += LC10A_INPUT * np.exp(-0.5 * (d / SIGMA_RF) ** 2) * vis
        n = max(1, math.ceil(dt / DT_SUB - 1e-9)); a = 1.0 - math.exp(-(dt / n) / TAU)
        for _ in range(n):
            u = m._W @ self.r + ext
            np.maximum(u, 0.0, out=u); u *= m._alive[:, None]
            self.r += a * (u - self.r)
        diff = self.r[m._dn[0]] - self.r[m._dn[1]]
        return self.k * 0.5 * (diff[:B] - diff[B:])


class Simple:
    """turn = k * bearing, optionally low-pass filtered with time constant tau (s)."""
    def __init__(self, k, tau=0.0):
        self.k, self.tau = k, tau

    def reset(self, B):
        self.c = np.zeros(B)

    def step(self, meas, seen, dt):
        target = np.where(seen, self.k * meas, 0.0)
        a = 1.0 if self.tau <= 0 else 1.0 - math.exp(-dt / self.tau)
        self.c = self.c + a * (target - self.c)
        return self.c


# ---------- harsher cameras ----------
def harsher(eps, noise_deg=2.0, shake_deg=0.0, dropout=0.05, seed=11):
    """Same target paths, new camera randomness. Noise = independent error each frame.
    Shake = a wobble that carries over between frames (camera jitter)."""
    rng = np.random.default_rng(seed)
    out = []
    for e in eps:
        F = len(e.noise)
        white = rng.standard_normal(F); z = rng.standard_normal(F); u = rng.random(F)
        a = math.exp(-(1.0 / e.rig.rate_hz) / SHAKE_TAU)
        w = np.empty(F); w[0] = z[0]
        for i in range(1, F):
            w[i] = a * w[i - 1] + math.sqrt(1 - a * a) * z[i]
        out.append(replace(e, noise=np.radians(noise_deg * white + shake_deg * w),
                           drop=u < dropout))
    return out


# ---------- tuning: same training episodes and loss rule for everyone ----------
def idle_turn(model):
    model.reset(1); c = 0.0
    for _ in range(30):
        c = model.step(np.zeros(1), np.zeros(1, bool), 1 / 15)
    return min(abs(math.degrees(float(c[0]))), 90.0)


def loss(model, world):
    return world.run(model)["mae_deg"] + idle_turn(model)


def tune_fly(variant, seed, world):
    m = Fly(variant, seed)
    def score(k):
        m.k = k
        return loss(m, world)
    mags = np.geomspace(300, 30000, 11)
    best = min((score(s * g), s * g) for s in (1, -1) for g in mags)[1]  # either sign
    best = min((score(g), g) for g in best * np.geomspace(0.65, 1.55, 7))[1]
    m.k = best
    return m


def tune_filtered(world):
    grid = [(k, t) for k in np.geomspace(1.5, 15, 13) for t in (0.0, 0.03, 0.06, 0.1, 0.15, 0.25, 0.4)]
    k, t = min(grid, key=lambda p: loss(Simple(*p), world))
    return Simple(k, t)


CONDITIONS = (
    [("noise", v, dict(noise_deg=v)) for v in (2, 5, 10, 20, 30)]
    + [("shake", v, dict(shake_deg=v)) for v in (0, 5, 10, 20, 30)]
    + [("dropped", v, dict(dropout=v / 100)) for v in (5, 20, 40, 60, 80)]
    + [("all three", 1, dict(noise_deg=15, shake_deg=15, dropout=0.3))]
)


def check_matches_kit():
    eps = benchmark_set()[::13]
    for model_b, model_k in ((Fly(), PursuitCircuit.from_pack()), (Simple(load_params("proportional")["k"]), ProportionalSteer())):
        res = World(eps).run(model_b, trace=True)
        gap = max(np.abs(res["az"][:len(e.t), b] - run_episode(model_k, e)["az"]).max()
                  for b, e in enumerate(eps))
        assert gap < 1e-8, gap
    print("fast simulator matches the kit's run_episode")


def main():
    t0 = time.time()
    check_matches_kit()
    train = World(training_set())
    ctrl = {"fly": [Fly()], "shuffled": [], "shuffled_kit_gain": [],
            "simple": [Simple(load_params("proportional")["k"])]}
    ctrl["simple_filtered"] = [tune_filtered(train)]
    print("filtered rule: k=%.2f tau=%.2f s" % (ctrl["simple_filtered"][0].k, ctrl["simple_filtered"][0].tau))
    for s in REWIRED_SEEDS:
        ctrl["shuffled"].append(tune_fly("rewired", s, train))
        ctrl["shuffled_kit_gain"].append(Fly("rewired", s))
        print(f"tuned shuffle {s}: gain {ctrl['shuffled'][-1].k:.0f}  ({time.time()-t0:.0f}s)", flush=True)
    bench = benchmark_set()
    rows = []
    for kind, level, kw in CONDITIONS:
        worlds = [World(harsher(bench, seed=s, **kw)) for s in NOISE_SEEDS]
        for name, models in ctrl.items():
            per = np.array([[list(w.run(m).values()) for w in worlds] for m in models])
            by_model = per.mean(1)  # average over camera seeds
            rows.append(dict(condition=kind, level=level, controller=name,
                             mae_deg=by_model[:, 0].mean(), mae_min=by_model[:, 0].min(),
                             mae_max=by_model[:, 0].max(), within10=by_model[:, 1].mean()))
        print(f"{kind} {level}: " + "  ".join(f"{r['controller']}={r['mae_deg']:.1f}" for r in rows[-5:]),
              f"({time.time()-t0:.0f}s)", flush=True)
        with open("noise_results.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, rows[0].keys()); wr.writeheader(); wr.writerows(rows)


if __name__ == "__main__":
    main()

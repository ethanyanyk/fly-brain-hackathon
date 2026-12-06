"""How many real-robot trials would show the fly's advantage?  (simulation-based estimate)

From the flybrain folder:   uv run python <path>/param_map/trial_count.py

Uses the best cell of the map (80% of frames lost, 10 deg noise). Paired = both controllers
get the same target path and the same lost/noisy frames, as a software-degraded camera allows.
"""
from math import comb
import numpy as np
import param_map as p
from noise_sweep import World


def at_least(x, T, q):
    return sum(comb(T, i) * q**i * (1 - q) ** (T - i) for i in range(x, T + 1))


def main(loss=0.8, noise=10):
    eps = [e for s in p.SEEDS for e in p.camera(p.benchmark_set(), loss, noise, None, s)]
    w = World(eps)
    sf, n = p.per_episode(w, p.Fly())
    ss, _ = p.per_episode(w, p.Simple(p.SIMPLE_K))
    kinds = np.array([e.kind for e in eps])
    for name, m in [("all tracks", n > 0), ("wandering target", (kinds == "walk") & (n > 0))]:
        f, s = sf[m] / n[m], ss[m] / n[m]
        d = f - s
        q = np.mean(d < 0)
        print(f"{name}: fly minus simple {d.mean():+.1f} deg, run-to-run sd {np.std(f, ddof=1):.1f}, "
              f"fly wins {q:.0%} of paired runs")
        for T in (5, 10, 15, 20):
            need = next(x for x in range(T + 1) if at_least(x, T, 0.5) < 0.05)
            print(f"  {T} paired trials: need >= {need} fly wins; chance of that: {at_least(need, T, q):.0%}")


if __name__ == "__main__":
    main()

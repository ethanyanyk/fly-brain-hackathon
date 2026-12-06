"""Does "keep the last turn when the camera loses the target" beat the fly circuit?

Put next to noise_sweep.py and run:   uv run python memory_check.py
"""
import numpy as np
from noise_sweep import (NOISE_SEEDS, Fly, Simple, World, benchmark_set, harsher, loss,
                         training_set)


def remember(base, hold):
    """Wrap a controller: repeat its last command for up to `hold` s when a frame is missing."""
    class Memory(base):
        def reset(self, B):
            super().reset(B)
            self.last, self.age = np.zeros(B), np.full(B, 1e9)

        def step(self, meas, seen, dt):
            out = super().step(meas, seen, dt)
            self.age = np.where(seen, 0.0, self.age + dt)
            self.last = np.where(seen, out, np.where(self.age <= hold + 1e-9, self.last, 0.0))
            return self.last.copy()
    return Memory


train = World(training_set())
grid = [(k, h) for k in np.geomspace(1.5, 15, 13) for h in (0, .07, .14, .27, .4, .6, 1.0)]
k, hold = min(grid, key=lambda p: loss(remember(Simple, p[1])(p[0]), train))
print("simple rule with memory: gain %.2f, memory %.2f s" % (k, hold))

models = {"fly": Fly(), "simple": Simple(6.086439774215445),
          "fly+memory": remember(Fly, hold)(), "simple+memory": remember(Simple, hold)(k)}
bench = benchmark_set()
for label, kw in [("normal", {}), ("noise 30", dict(noise_deg=30)), ("shake 30", dict(shake_deg=30)),
                  ("dropped 40", dict(dropout=.4)), ("dropped 60", dict(dropout=.6)),
                  ("dropped 80", dict(dropout=.8)),
                  ("all three", dict(noise_deg=15, shake_deg=15, dropout=.3))]:
    worlds = [World(harsher(bench, seed=s, **kw)) for s in NOISE_SEEDS]
    print(f"{label:11s} " + "  ".join(
        f"{n} {np.mean([w.run(m)['mae_deg'] for w in worlds]):.1f}" for n, m in models.items()), flush=True)

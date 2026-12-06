"""The organizers' simulated dog dashboard, with a worse camera (simulation only).

    cd ~/flybrain
    NOISE=15 SHAKE=15 DROP=0.3 uv run python noisy_dog.py --mock --open --target walk --controller connectome

Change --controller to rewired or proportional to compare.
NOISE = random error per frame (deg), SHAKE = camera wobble (deg), DROP = share of frames lost.
Note: this dashboard's "rewired" uses one shuffle with the fly's output gain (not re-tuned).
"""
import math, os
from dataclasses import replace

import numpy as np
from fly_pursuit import cli, sim

NOISE = float(os.environ.get("NOISE", 15))
SHAKE = float(os.environ.get("SHAKE", 15))
DROP = float(os.environ.get("DROP", 0.3))
SHAKE_TAU = 0.2


class NoisySim(sim.PursuitSim):
    def __init__(self, *a, **kw):
        self._wobble = 0.0
        self._shake_rng = np.random.default_rng(kw.get("seed", 0) + 99)
        super().__init__(*a, **kw)
        self.rig = replace(self.rig, noise_deg=NOISE, dropout=DROP)

    def _frame(self, dt_frame):
        a = math.exp(-dt_frame / SHAKE_TAU)
        self._wobble = a * self._wobble + math.sqrt(1 - a * a) * self._shake_rng.standard_normal()
        model = self.model

        class Shaken:  # adds the wobble to what the controller sees
            def step(_, meas, dt, arousal=1.0):
                if meas is not None:
                    meas += math.radians(SHAKE) * self._wobble
                    self.measured = meas
                return model.step(meas, dt, arousal=arousal)

        self.model = Shaken()
        try:
            super()._frame(dt_frame)
        finally:
            self.model = model


sim.PursuitSim = NoisySim
raise SystemExit(cli.main())

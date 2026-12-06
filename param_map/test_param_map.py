"""Checks for the parameter-map code.  From the flybrain folder:
    uv run pytest <path>/param_map/test_param_map.py -q
"""
import numpy as np
import param_map as p
from noise_sweep import check_matches_kit


def _gaps(drop):
    edges = np.flatnonzero(np.diff(np.r_[0, drop.astype(int), 0]))
    return np.diff(edges)[::2]


def test_fast_simulator_matches_kit():
    check_matches_kit()


def test_independent_losses_hit_target_share():
    eps = p.camera(p.benchmark_set(), 0.6, 2, None, 11)
    lost = np.concatenate([e.drop for e in eps]).mean()
    assert abs(lost - 0.6) < 0.02


def test_bursty_losses_hit_share_and_gap_length():
    eps = p.camera(p.benchmark_set(), 0.8, 2, 1.0, 11)
    drop = np.concatenate([e.drop for e in eps])
    assert abs(drop.mean() - 0.8) < 0.03
    assert abs(_gaps(drop).mean() / 15 - 1.0) < 0.15  # seconds


def test_impossible_combination_is_skipped():
    assert p.camera(p.benchmark_set()[:2], 0.8, 2, 0.2, 11) is None


def test_noise_has_requested_size():
    eps = p.camera(p.benchmark_set(), 0.2, 20, None, 11)
    sd = np.degrees(np.concatenate([e.noise for e in eps]).std())
    assert abs(sd - 20) < 1


def test_memory_holds_then_stops():
    m = p.with_memory(p.Simple, hold=0.2)(5.0)
    m.reset(1)
    seen, unseen = np.ones(1, bool), np.zeros(1, bool)
    assert m.step(np.array([0.1]), seen, 1 / 15)[0] == 0.5
    assert m.step(np.zeros(1), unseen, 1 / 15)[0] == 0.5      # held
    for _ in range(3):
        out = m.step(np.zeros(1), unseen, 1 / 15)
    assert out[0] == 0.0                                       # released after 0.2 s

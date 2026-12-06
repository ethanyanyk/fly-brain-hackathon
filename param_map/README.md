# Parameter maps: where does the fly circuit beat a simple rule?

Simulation only (Neuraffica/flybrain pursuit benchmark, organizers' assumed camera and motor settings).

Each cell = 114 benchmark episodes x 3 camera seeds = 342 runs; 95% intervals from a paired episode bootstrap. Every controller keeps the gain tuned at normal conditions.

- **Map A:** share of frames lost (5-80%, independent single misses) x camera noise (2-30 deg)
- **Map B:** share of frames lost x average gap length (single frames, 0.3, 0.5, 1, 2 s). Impossible combinations are skipped.

Controllers: fly circuit, simple rule (turn = 6.09 x bearing, stop when nothing seen), simple rule with memory (gain 5.75, repeats last turn for up to 1 s), fly with the same memory, and 3 shuffled wirings with re-tuned gains.

## Findings
- Fly beats the plain simple rule wherever 40% or more of frames are lost as single misses (up to -4.5 deg at 80% lost / 10 deg noise).
- Fly beats **both** simple rules only when frames are often lost **and** the camera is noisy (60-80% lost with 20-30 deg noise; 80% lost with 10 deg noise). Margin 1.8-4.5 deg, about 5-13% less error.
- With a reliable camera, the simple rule with memory wins by about 5 deg.
- Long gaps (1 s or more, like a target behind an obstacle) remove the fly's advantage.
- Fly beats all 3 shuffled wirings in every cell.

## Caveats
- 45 cells tested, so a few borderline cells may be chance; the winning region is a consistent block.
- The memory rule's 1 s hold was tuned at normal conditions, not per cell. No Kalman-filter baseline yet.
- Run-to-run variation is large (sd about 27 deg); a hardware test needs about 20 paired trials to show the effect reliably.

## Files
- `param_map.py`: runs map A or B, writes `param_map_A.csv` / `param_map_B.csv`
- `plot_map.py`: draws `param_map.png`
- `trial_count.py`: how many paired robot trials would show the fly's advantage (about 20 for a 90% chance at the best cell)
- `input_example.py`: prints exactly what a controller receives each frame (one bearing, or nothing). No video or images are used.
- `test_param_map.py`: checks the fast simulator matches the kit, the camera model hits its lost-frame share, gap length and noise, impossible cells are skipped, and the memory rule holds then releases

## Run
From the flybrain kit folder (the scripts import `../noise_sweep/noise_sweep.py` automatically):

    uv run pytest path/to/param_map/test_param_map.py -q
    uv run python path/to/param_map/param_map.py A      # about 10 min
    uv run python path/to/param_map/param_map.py B      # about 10 min
    uv run --with matplotlib python path/to/param_map/plot_map.py   # run inside param_map/
    uv run python path/to/param_map/trial_count.py
    uv run python path/to/param_map/input_example.py

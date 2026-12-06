# Regular-beat camera test: fly vs simple rules vs a trained network

Simulation only (Neuraffica/flybrain pursuit benchmark, organizers' assumed camera and motor settings).

**Camera:** a power-saving detector that reports only every 3rd or 5th frame (random starting phase per episode), plus random bearing noise (10 or 20 deg). Each row = 114 benchmark episodes x 3 camera seeds = 342 runs; brackets are paired 95% bootstrap intervals.

**Controllers**
- Fly circuit (1 tuned number), shuffled wirings (3) and random-graph wirings (3), each with its own tuned gain
- Simple rule (turn = 6.09 x bearing) and simple rule with 1 s memory
- A small recurrent neural network: 8 hidden units, 96 tuned numbers, trained by evolution strategies on the kit's training episodes, mirror-averaged like the fly so it cannot turn when nothing is seen. Trained twice: on a normal camera, and on the bad camera (1 in 5 frames, 10 deg).

## Results: average aiming error (deg, lower is better)

| Camera | Fly | Simple | Simple+memory | Net (normal) | Net (bad camera) | Shuffled | Random |
|---|---|---|---|---|---|---|---|
| Normal | 14.6 | 12.8 | 9.0 | 7.8 | 22.6 | 26.6 | 27.0 |
| 1 in 3, 10 deg | 23.9 | 29.7 | 17.7 | 37.5 | 23.7 | 39.7 | 35.4 |
| 1 in 5, 10 deg | 28.9 | 34.7 | 26.6 | 42.1 | 26.3 | 42.1 | 39.1 |
| 1 in 3, 20 deg | 28.2 | 33.3 | 25.4 | 37.5 | 36.0 | 44.4 | 39.8 |
| 1 in 5, 20 deg | 31.8 | 36.3 | 37.0 | 44.8 | 37.6 | 43.7 | 41.5 |

## Findings
- Fly beats every other controller only at 1 in 5 frames with 20 deg noise (vs simple+memory -5.2 [-8.7, -1.8]).
- Fly beats the plain simple rule on every degraded camera (by 4.6-5.8 deg) and shuffled/random wirings everywhere.
- Simple rule with memory beats the fly at 1 in 3 frames.
- The network trained on a normal camera is the best on a normal camera and the worst on every degraded one (fly better by 9-14 deg). Trained on the bad camera, it ties or beats the fly at exactly that setting but loses by 6-8 deg at 20 deg noise.

## Caveats
Simulation only; one network design and training method; conditions chosen to test this idea; random phase per episode, not a real camera's timing.

## Run
From the flybrain kit folder (imports `../noise_sweep` and `../param_map` automatically), about 5 minutes:

    uv run python path/to/beat_test/beat_test.py

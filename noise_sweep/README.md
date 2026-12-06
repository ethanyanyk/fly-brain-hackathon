# Camera noise sweep: fly pursuit circuit (simulation only)

Needs the organizers' kit, [Neuraffica/flybrain](https://github.com/Neuraffica/flybrain) (tested at commit `7430231`).
Copy the `.py` files into the `flybrain` folder, then run:

```bash
uv run python noise_sweep.py      # writes noise_results.csv (about 20 min on 2 cores)
uv run python memory_check.py     # "keep the last turn for up to 1 s" comparison
uv run --with matplotlib python plot.py noise_results.csv noise_chart.png
uv run --with matplotlib --with pillow python anim.py     # writes dog_bad_camera.gif
NOISE=15 SHAKE=15 DROP=0.3 uv run python noisy_dog.py --mock --open --target walk --controller connectome
```

## Setup

Gains are tuned on the kit's 38 training episodes at normal noise, then tested on its 114 benchmark
episodes, averaged over 3 camera seeds. There are 10 shuffled wirings, each with its own re-tuned gain.

## Results

Average aiming error in degrees (lower is better):

| Camera | Fly | Shuffled (mean of 10) | Simple rule |
|---|---|---|---|
| Normal | 14.9 | 32.2 | 13.5 |
| Noise 30 deg | 26.7 | 49.7 | 26.4 |
| Shake 30 deg | 39.1 | 52.1 | 37.0 |
| 80% frames lost | 30.4 | 42.1 | 33.9 |
| Noise 15 + shake 15 + 30% lost | 29.5 | 48.2 | 29.7 |

## What this does and does not show

- The fly wiring beats the shuffled average in every condition tested. At 30 deg shake the best shuffle ties it.
- It does not show the fly wiring is specifically noise-resistant: under shake its error rises more than shuffled.
- It does not show the fly circuit beats a simple rule in general. See `memory_check.py`.
- Camera and motor settings are assumptions, and nothing has run on the real robot.
- `anim.py` and the live dashboard are single runs. Quote the sweep averages instead.

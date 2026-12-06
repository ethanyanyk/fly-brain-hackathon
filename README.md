# What a fly is meant to do

As we all know, a fruit fly is lowkey stupid. It can't analyze anything remotely complex, but what it's really good at is being a fly.

When it chases something, it's tiny and moving fast, so its view is blurry and constantly shaking. A simple hard-coded rule can chase a target too, but nobody designed that rule for a view this bad. The fly's wiring was trained by evolution.

So we took that wiring straight from the [FlyWire](https://flywire.ai) connectome and used it for what a fly is meant to do: track. It crushes a scrambled copy of itself, and when the view breaks down it outlasts the hand-coded rule.

[![Demo video](https://img.youtube.com/vi/GZo0Xt3iHlM/maxresdefault.jpg)](https://youtu.be/GZo0Xt3iHlM)

The [demo video](https://youtu.be/GZo0Xt3iHlM) is the fly's-eye chase: a normal view, a 30° shake stress test, 60% dropped frames, then scrambled wiring.

**The one-line version:** we run the fly's real pursuit circuit as a controller. Every connection comes from the connectome. We fit one number, the output gain. The neuron dynamics are a simple guess.

## The circuit

Motion-detecting **LC10a** cells spot the target. Two relay types, **AOTU019** and **AOTU025**, pass it along. **DNa02** neurons on each side steer left or right.

This is the courtship pursuit circuit from a female FAFB brain (the layout is shared by both sexes). The model is a rate network with one fitted output gain.

## What the fly sees

The controller never sees pixels. Each frame it gets one number: the angle of the target from straight ahead, plus delay, dropout, and noise. In the demo we:

- crank the shake up to **30°** as a stress test, well past normal flight jitter
- drop **60%** of frames, so the fly is flying blind most of the time
- then shuffle the connections, keeping the same cell types and counts

The animation in [`noise_sweep/dog_bad_camera.gif`](noise_sweep/dog_bad_camera.gif) shows how a shaky, lossy camera looks in practice.

## Results

Aiming error on the pursuit benchmark (degrees, lower is better):

| Model | Aiming error |
|---|---:|
| Real fly wiring | **14.3°** |
| Simple "turn toward the target" rule | 13.8° |
| Scrambled wiring (same types and counts) | 53.5° |

Real wiring beat shuffled wiring in **all 40 conditions** we tested.

On a clean view, the simple rule does just as well. As frames drop out, the real wiring pulls ahead:

| Frames lost | Fly wiring | Simple rule |
|---|---:|---:|
| 60% | 22.1° | 24.6° |
| 80% | 30.4° | 33.9° |

In our model, the fly's wiring is more resilient to dropped frames than a simple rule. We are not claiming it is better in general.

Further sweeps in this repo, including camera noise, gap length, and a small trained network, are in:

- [`noise_sweep/`](noise_sweep/) — noise, shake, and dropout ([chart](noise_sweep/noise_chart.png))
- [`param_map/`](param_map/) — where the fly beats the simple rule ([map](param_map/param_map.png))
- [`beat_test/`](beat_test/) — a regular-beat camera versus a trained recurrent net

## How to run

**Pursuit experiments** need the organizers' kit, [Neuraffica/flybrain](https://github.com/Neuraffica/flybrain) (tested at commit `7430231`). Copy the experiment scripts into that repo, then:

```bash
# noise sweep (~20 min on 2 cores)
uv run python noise_sweep/noise_sweep.py
uv run --with matplotlib python noise_sweep/plot.py noise_sweep/noise_results.csv noise_sweep/noise_chart.png

# parameter maps (~10 min each)
uv run python param_map/param_map.py A
uv run python param_map/param_map.py B

# regular-beat camera test (~5 min)
uv run python beat_test/beat_test.py
```

Each folder's README has the full setup, commands, and caveats.

**Optic-lobe column experiments** (MNIST, moving edges, SAEs) are documented in the section below.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
./get_data.sh          # ~0.9 GB of public FlyWire + MNIST files into data/
.venv/bin/python -I build_column.py
.venv/bin/python train.py --model column --lr 0.03 --seed 0
.venv/bin/python analyze.py
```

## Limitations

- The neuron dynamics are a simple rate-model guess, with one fitted gain.
- These pursuit results are from simulation, using the kit's assumed camera and motor settings. Nothing here has run on the real robot.
- The 30° shake is a stress test, not a measurement of how much a real fly's head wobbles.
- The connectome we used is a female (FAFB) brain. The circuit layout is the same in the male, but our male-brain model did not reproduce the dropped-frame resilience, likely because it is missing courtship state.
- A simple rule matches the fly on clean input. Memory-augmented rules and networks trained on a bad camera can tie or beat it in some conditions (see [`param_map/`](param_map/) and [`beat_test/`](beat_test/)).

**Next:** compare against more trained networks, add real neuron dynamics and the male courtship state, and run on hardware.

## Team

[Alex Zhang](https://github.com/alex-zhekai-zhang), [Ethan](https://github.com/ethanyanyk), [Amy (Yuhan) Wu](https://github.com/ywu321-neuro), and [Raymond Mak](https://github.com/raymondymmak). Built for the Neuraffica Fly Brain hackathon, 5 December 2026.

---

# Additional experiments: one optic-lobe column as a trainable RNN

The work below asks a different question: can an optic-lobe *column*, trained as an RNN, classify MNIST or detect moving edges? That wiring was not evolved for digit recognition, and random sparse nets often win there. The pursuit results above are the ones we are pitching.

## Data
Codex (codex.flywire.ai) puts every download behind a Google sign-in, so the same FlyWire v783
release was taken from its public mirrors:

| file | source |
|---|---|
| `data/proofread_connections_783.feather` (16.8M rows, per-neuropil synapse counts + NT predictions) | Zenodo 10676866 — official FlyWire connectivity release, identical to the Codex download |
| `data/neuron_annotations_v2.1.0.tsv.gz` (cell types incl. all optic-lobe types, side, positions) | FlyWire annotation table v2.1.0 (Zenodo 21549559) |
| `data/codex/column_assignment.csv.gz` (column of every optic-lobe neuron, used for the 127-column patch) | Codex column assignment (Matsliah et al. 2024), public at `storage.googleapis.com/flywire-data/codex/data/fafb/783/` |

The data is not in this repository. `./get_data.sh` downloads all of it, plus MNIST (about 0.9 GB); `pip install -r requirements.txt` installs the Python packages.

## The column (`build_column.py` → `column_neurons.csv`, `column_edges.csv`)
Codex's `column_assignment` table (Matsliah et al. 2024) isn't public outside the login, so the column
was re-derived by connectivity:

1. Seed: the right-side Mi1 nearest the centre of the eye (median Mi1 position).
2. For each column-wide type (one cell per ommatidium) add the cell with the most synapses onto the
   column so far, then re-assign every slot given all the others until nothing changes (converged in
   2 sweeps).
3. Types: R1-6, R7, R8 → L1–L5 → Mi1, Mi4, Mi9, C2, C3, T1 → Tm1, Tm2, Tm3, Tm4, Tm9, Tm20 →
   T2, T2a, T3 → T4a-d (lobula plate), T5a-d (lobula/lobula plate).
4. Edges: total synapse count ≥ 5 (the Codex default threshold).

**Result: 32 neurons, 99 connections, 1,989 synapses.** These span lamina → medulla → lobula →
lobula plate (`in/out_neuropils` in the CSV). Single-cell-per-column types (L1, L2, L5, C3, T1, Mi9,
Tm20…) are assigned with a 13–50× margin over the runner-up. T4/T5/T2/T3/Tm3/Tm4 have narrower
margins because their dendrites span several columns.

FAFB caveats: the lamina is only partly reconstructed, so only 2 of the 6 R1-6 cells synapse on this
cartridge (the other 4 were dropped). L3 receives no ≥5-synapse input from them. R7 and R8 have no
≥5-synapse path to any output neuron inside the column.

## Model (`train.py`)
A perceptron neuron with one free weight per connection:

    h_{t+1} = tanh(W h_t + U x_t + b),   W[post, pre] nonzero only on the 99 connectome edges

- **Input:** MNIST is presented one row per step (28 steps × 28 pixels), then 3 zero-input steps
  (the input→output path length) so signal reaches the deepest cells.
- **Input projection:** U maps pixels onto the 4 photoreceptors only.
- **Readout:** linear, from the 17 neurons that send output to the lobula or lobula plate.
- **Training:** backprop through time over all 31 steps; Adam with a one-cycle schedule, 40 epochs,
  batch 128, gradient clipping at 1.
- **Initialisation:** W starts at sign × log(1+synapses). The sign comes from the predicted
  neurotransmitter (GABA/Glu negative; photoreceptors histaminergic, so negative).

*Per synapse vs per connection:* the synapses between one pair of neurons all multiply the same
presynaptic activity, so N per-synapse weights collapse to their sum. That is exactly one weight per
connection, so 99 is the honest functional parameter count. The 32-neuron dense RNN (2,282
parameters) happens to match a literal one-per-synapse count (1,989 + 324 other parameters = 2,313).

**Fairness:** each model's learning rate was picked from {1e-3, 3e-3, 1e-2, 3e-2, 1e-1} on a 5k
validation split taken from the training set. Every best value fell inside the grid. Final runs:
5 seeds each, full 60k training set, 10k test set.

## Results (`results/summary.csv`, `results/comparison.png`)

| model | params | test acc (mean ± sd, 5 seeds) |
|---|---:|---:|
| **Fly column (connectome-wired)** | 423 | **72.7 ± 11.6 %** |
| Fly column, signs fixed by NT (Dale's law) | 423 | 69.5 ± 8.6 % |
| Fly column, pixels into L1–L5 instead of photoreceptors | 451 | 78.5 ± 7.2 % |
| Random wiring, same 99 weights / same in & out cells | 423 | 85.1 ± 3.0 % |
| Random internal wiring, fly photoreceptor edges kept | 423 | 83.1 ± 4.7 % |
| Fly wiring, initial weights shuffled across its edges | 423 | 81.3 ± 2.2 % |
| Degree-preserving shuffle (same in/out degree per neuron) | 423 | 82.6 ± 5.4 % |
| Fly wiring, random init N(0, 1/fan-in) | 423 | 81.2 ± 3.3 % |
| Degree-preserving shuffle, random init | 423 | 81.8 ± 2.7 % |
| Random wiring, random init | 423 | 86.2 ± 1.3 % |
| Fully connected column (all 32×32 weights, fly input/readout cells) | 1,348 | 92.8 ± 1.4 % |
| **Dense vanilla RNN, parameter-matched (9 units)** | 442 | **65.3 ± 5.8 %** |
| MLP on 7×7-pooled MNIST, parameter-matched (7 hidden) | 430 | 90.2 ± 0.4 % |
| Dense vanilla RNN, 32 units (same neuron count) | 2,282 | 94.1 ± 0.8 % |

![comparison](results/comparison.png)

### Reading it
- **The fly column beats a parameter-matched dense RNN** (72.7 vs 65.3 %). At ~430 parameters,
  sparsity buys 32 neurons of state where a dense network can afford only 9.
- **Random sparse wiring with the same budget does better.** To separate starting weights from
  wiring, every sparse model was rerun with the same topology-agnostic init, w ~ N(0, 1/fan-in)
  (`--init random`; 5 seeds; Welch t-tests):

| change made | accuracy | gain |
|---|---|---:|
| fly wiring, connectome-derived starting weights | 72.7 % | |
| fly wiring, random starting weights | 81.2 % | +8.5 (p = 0.18; one connectome-init seed collapsed to 52 %) |
| random partners, each neuron's in/out-degree kept | 81.8 % | +0.6 (p = 0.74, no real difference) |
| fully random edges | 86.2 % | +4.4 (fly vs random: p = 0.02) |

- **The connectome starting weights hurt and make training unstable.** Replacing them with random
  values (or with the same values shuffled over the edges, 81.3 %) gives ~81 % with a narrow seed
  spread. Overall scale isn't the issue: spectral radius ≈1.0 either way. The fly's relative weights
  (strong L1/L2 → Mi1/Tm1, inhibitory C3/L1/Mi4) suit local contrast and motion, and are a worse
  starting point for this task.
- **With a fair init, the fly wiring is still ~5 points worse than random wiring, and the degree
  structure explains all of it.** Rewiring to random partners while keeping each neuron's in- and
  out-degree performs the same as the fly column. 10 of the 32 neurons (T4b-d, T5a-d, T2a, T1, R8)
  have no outgoing connection inside the column, so they hold no state, and recurrence is confined to
  a 17-neuron medulla core. Which specific partners each neuron has doesn't matter.
- **Ranking at ~430 parameters (fair init):** random sparse 86 % > fly column 81 % > dense RNN 65 %.
- **An isolated column isn't a self-contained circuit.** Only ~29 % of its neurons' synapses stay
  inside the column; T4/T5 keep only 0–5 % of their outputs. Most input comes from neighbouring
  columns and wide-field cells (Pm, Dm, Mi13, TmY).
- **A memory-span test didn't separate the models.** With only the last k rows shown, every model
  degrades similarly (`results/memory_span.json`), so "the column can't remember" is not the
  explanation.
- **A fully connected column is just a standard RNN.** With every connection present, the neuron
  labels carry no information. The only fly-specific parts left are the 4 input and 17 readout
  cells, which cost ~1 point (92.8 % vs 94.1 % for a plain 32-unit RNN).


## Experiment 2: moving-edge direction on a multi-column patch

A single column sees one point in space, so it can't detect which way an edge moves. In the fly,
T4/T5 get their direction tuning from neighbouring columns.

**Patch (`build_patch.py` → `patch_neurons.csv`, `patch_edges.csv`)**
- **Neighbour search:** candidate columns were built around the 49 Mi1 cells nearest the centre
  Mi1, each placed at the median position of its members on the local medulla surface.
- **Ring:** the nearest distinct columns within 14 µm. Only **5** exist; the next distinct columns
  start at ~16 µm, so the patch is the centre + 5 neighbours rather than a full hexagon of 7.
- **Ownership:** all columns were refined jointly so every neuron belongs to exactly one column.
- **Result:** 6 columns, **204 neurons, 742 connections (≥5 synapses), 133 of them between
  columns.** Neighbouring Mi1/Mi9/Tm3 feed the centre T4s, the classic ON-motion inputs. Only 3
  neighbour connections reach the centre T5s.

**Task (`train_motion.py`)**
- **Stimulus:** a blurred luminance edge sweeps across the patch over 18 steps. 16 classes =
  ON/OFF × 8 directions 45° apart, each jittered ±15°. Speed, contrast (0.05–0.3), mean luminance
  and start position are random, with noise σ = 0.05.
- **Input:** each light-driven cell (photoreceptors plus L1–L3, standing in for FAFB's partly missing
  R1-6→L synapses) receives only its own column's luminance, through one trainable gain.
- **Readout:** the time-averaged activity of the **centre column's 8 T4/T5 cells only**. A readout
  pooled over all columns compares the columns itself: with all between-column wiring cut it still
  scored 99.8% on an easier version of the task.
- **Fairness:** random init N(0, 1/fan-in) unless noted; learning rate tuned per model on a
  validation set; 5 seeds × 4,000 steps; 10k test sequences.

| model | params | test acc |
|---|---:|---:|
| Fly patch, random init | 1,138 | 66.3 ± 0.5 % |
| Fly patch, connectome init | 1,138 | 65.9 ± 1.6 % |
| Shuffle keeping each neuron's degree **and** the number of between-column connections | 1,138 | 74.1 ± 0.4 % |
| Degree-preserving shuffle | 1,138 | 74.0 ± 0.8 % |
| Random wiring | 1,138 | 74.5 ± 0.5 % |
| Dense vanilla RNN, parameter-matched (26 units, fed the 6 luminances) | 1,144 | 73.7 ± 0.7 % |
| Fly patch, between-column connections cut | 1,005 | 12.4 % (chance) |
| Centre column alone | 294 | 12.5 % (chance) |

![motion](results_motion/motion_comparison.png)

**Reading it**
- **The wiring between columns does all the work.** Cutting it, or using a single column, drops
  accuracy to chance for direction once polarity is known (12.5 %).
- **The fly wiring trails every control by ~8 points.** The seed spread is under 1 point, so the
  gap is clear. Starting weights don't matter here (connectome vs random: 65.9 vs 66.3 %).
- **What was ruled out:**
  - each neuron's number of connections;
  - the amount of between-column wiring (a shuffle that keeps both still reaches 74 %);
  - ON vs OFF: no asymmetry (66 vs 67 %), despite the sparse neighbour→T5 wiring.
- **Remaining structural differences:**
  - the fly has no direct light-cell→T4/T5 shortcuts (the shuffles have ~8);
  - 20 % of neighbour-column→centre-T4/T5 routes don't exist in the fly (0 % in the shuffle);
  - the fly's recurrent core is smaller (83 vs ~101 neurons).
  These haven't been tested individually.
- **No fly-like tuning emerged.** The trained centre T4 cells don't come to prefer ON edges or the
  T5 cells OFF edges (`results_motion/t4t5_tuning.csv`). The readout pools both cell families, so
  nothing in training pushes them apart.


## Experiment 3: few-shot MNIST (10 images per class)

`fewshot_mnist.py`.

**Protocol (identical for every model):**
- **Data:** 5 seeds, each drawing its own 100-image training subset (10 per class); every model
  sees the same 5 subsets.
- **Training:** full-batch Adam for 1,500 steps.
- **Model selection:** the best checkpoint and the learning rate (grid extended until every optimum
  was interior) were chosen on a fixed 1,000-image validation split, then scored on the 10k test
  set. Comparisons use paired t-tests over the 5 subsets.
- **Frozen models:** recurrent weights fixed; only the input projection, biases and readout train.

| model | trainable / total params | test acc | train acc |
|---|---:|---:|---:|
| MLP on 7×7-pooled image, h = 7 | 430 / 430 | 68.0 ± 2.8 % | 99 % |
| MLP on 7×7-pooled image, h = 5 | 310 / 310 | 63.3 ± 2.2 % | 93 % |
| Fully connected column | 1,348 / 1,348 | 39.7 ± 8.9 % | 86 % |
| Random wiring, random init | 423 / 423 | 37.5 ± 2.3 % | 80 % |
| Fly column, random init | 423 / 423 | 34.6 ± 4.8 % | 83 % |
| Fly column, connectome init | 423 / 423 | 33.2 ± 4.5 % | 70 % |
| Dense RNN, 32 units | 2,282 / 2,282 | 33.2 ± 2.7 % | 83 % |
| **Fly column, connectome weights frozen** | 324 / 423 | **32.6 ± 2.4 %** | **50 %** |
| Degree-preserving shuffle, random init | 423 / 423 | 31.6 ± 3.9 % | 78 % |
| Degree-preserving shuffle, frozen | 324 / 423 | 31.3 ± 7.7 % | 75 % |
| Random wiring, frozen | 324 / 423 | 30.1 ± 2.9 % | 63 % |
| Dense RNN, 7 units (matches frozen trainable count) | 332 / 332 | 28.1 ± 2.0 % | 52 % |
| Dense RNN, 9 units, parameter-matched | 442 / 442 | 28.1 ± 2.5 % | 70 % |

**Reading it**
- **With 100 images, the input format dominates.** Every row-by-row recurrent model scores 28–40 %.
  A 430-parameter MLP that sees the whole pooled image at once reaches 68 %.
- **Few data doesn't produce a fly advantage over sparse controls.** Fly vs random wiring: −2.9
  points (p = 0.22). Fly vs degree-preserving shuffle: +3.0 points (p = 0.39). Frozen fly vs frozen
  random: +2.4 points (p = 0.28). Frozen fly vs frozen shuffle: +1.3 points (p = 0.72).
- **Sparse beats dense, borderline.** Fly column vs parameter-matched dense RNN: +5 to +7 points
  (p ≈ 0.08).
- **The frozen fly column beats a dense RNN with the same number of trainable parameters**
  (+4.4 points, p = 0.02). It also overfits least: 50 % train vs 33 % test, an 18-point gap, against
  40–50 points for the trained sparse models. It matches the fully trained fly column (−2.0 points,
  p = 0.45) with a quarter fewer trainable parameters.
- **Power:** with 5 subsets, differences under ~5 points can't be resolved.


## Experiment 4: default vs connectome-informed SAEs

`sae_mnist.py` (32-neuron column) · `build_big_patch.py`, `big_mnist.py`, `sae_big.py` (127-column
patch) · `analyze_sae.py` → `results_sae/`.

**Subject network.**
- **Patch:** every column-assigned neuron (Codex `column_assignment`, Matsliah et al. 2024) in the 127
  columns within hex distance 6 of column 424: **3,830 neurons, 31 cell types, 20,349 connections**.
  Codex's table confirms our hand-built column (27 of 30 typed neurons match column 424; our R7/R8
  were wrong).
- **Training:** MNIST is shown on the eye, sampled at the column positions and held for 8 steps.
  Pixels enter R7, R8 and L1–L3; the readout is linear from the lobula/lobula-plate cells. Trained
  with BPTT from connectome starting weights.
- **Result:** **98.0 %** test accuracy (3 seeds). Its neurons are strongly polysemantic: digit
  selectivity 0.08 on a 0–1 scale.

**Dictionaries** (7,660 features; TopK k = 32):
- **TopK SAE** and **L1 SAE** (λ chosen to bring L0 near 32; it landed at ~15).
- **Connectome SAE:** each feature is anchored on one neuron, and its decoder is limited to that
  neuron and its direct synaptic partners (median 9 neurons).
- **Controls:** the same SAE built on a degree-preserving rewired graph, and on random neuron groups
  of the same sizes.

**Results on the patch** (3 networks × 2 SAE seeds):

| | unexplained variance | digit selectivity (splitting) | feature-ablation r (prediction) | accuracy with final state reconstructed |
|---|---:|---:|---:|---:|
| Raw neurons | 0 | 0.09 | −0.02 | 96.9 % |
| TopK SAE | 0.08 | 0.22 | 0.30 | 95.6 % |
| L1 SAE | 0.24 | **0.40** | **0.38** | 92.1 % |
| Connectome SAE | 0.74 | 0.17 | 0.16 | 55.6 % |
| Rewired-graph SAE | 0.88 | 0.33 | 0.09 | 35.5 % |
| Random-group SAE | 0.88 | 0.32 | 0.08 | 30.7 % |

**Reading it**
- **Default SAEs work.** On a faithful reconstruction they split polysemantic neurons (selectivity
  0.09 → 0.22–0.40), and their digit labels predict what removing a feature does to the outputs
  (r 0.30–0.38, against ~0 for raw neurons).
- **The connectome SAE, as built, loses to both default SAEs** on splitting, on prediction and on
  fidelity. With k = 32 active features of ~9 neurons each, at most ~300 of 3,830 neurons can be
  reconstructed, so it can't capture the network's distributed state. This is a design flaw of
  the hard mask at this sparsity, not a fidelity-matched comparison.
- **Real wiring beats fake wiring:**
  - fidelity: unexplained variance 0.74 vs 0.88, p < 0.01;
  - feature-ablation prediction: 0.16 vs 0.08–0.09; not significant with 3 networks (p = 0.14–0.27),
    but significant in the 32-neuron column (+0.11, p = 0.03).

  Features restricted to real synaptic neighbourhoods capture more of the network's structure than
  equally local features over fake wiring.
- **Splitting and predicting aren't the same thing.** Rewired/random SAEs score high on
  selectivity (0.32) but low on prediction (0.08), because a dictionary that drops most of the state
  can look monosemantic. Within each dictionary, a feature's selectivity barely predicts how well its
  label predicts its ablation (Spearman −0.02 to +0.08).
- **Lesion prediction failed for every method, but the fault is in my predictor, not the
  lesions.** It scored each feature by which digits it is *active* for, multiplied by how much
  activity the lesion removes from the final state (r ≈ −0.05 to −0.02 for all dictionaries,
  raw neurons included). Two checks show that lesions are predictable
  (`lesion_diag_readout.py`, `lesion_diag_gradient.py`):
  - zeroing the lesioned cells in the final state and passing it through the network's own readout
    predicts each lesion's per-digit damage at r = 0.6–0.9 (lesions that hit readout cells);
  - a first-order gradient predictor through all 8 steps predicts r = 0.81–0.85 for lesions of
    upstream-only cell types (R7, R8, L1–L5, Mi1, …), 0.83–0.92 for types that include readout
    cells, and 0.61–0.74 for scotomas.

  So the recipe failed for two reasons. First, the digits a feature is active for are a poor guide to
  what the readout does with it (the feature-ablation r of 0.3–0.4 already showed this, and summing
  over many features compounds the error). Second, upstream lesions act only through the network's
  dynamics. A fair lesion test needs each feature scored by its causal effect, not its digit
  preference.
- **Caveats:** dictionaries aren't matched on fidelity (L1 ended at L0 ≈ 15); 3 networks; the digit
  is the only concept scored.

## Reproduce
```
python3 -m venv .venv && .venv/bin/pip install torch torchvision numpy pandas pyarrow matplotlib
# download the two data files above into data/
.venv/bin/python -I build_column.py
.venv/bin/python train.py --model column --lr 0.03 --seed 0      # add --init random for N(0,1/fan-in) recurrent weights
# models: column column_dale column_lamina_in column_randinit column_dense
                                                                  # random_sparse random_internal random_degree rnn_matched rnn_32 mlp_matched
.venv/bin/python analyze.py
# moving-edge experiment
.venv/bin/python -I build_patch.py
.venv/bin/python train_motion.py --model patch --lr 0.03 --seed 0   # see train_motion.py for models
.venv/bin/python analyze_motion.py
# few-shot MNIST
.venv/bin/python fewshot_mnist.py --model column_frozen --lr 0.003 --seed 0
```

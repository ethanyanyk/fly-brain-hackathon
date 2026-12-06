"""Extract a patch of the centre column + its nearest neighbour columns (5 found; see README) of the right optic lobe.

Each column is assembled with the same connectivity rule as build_column.py (one cell per
column-wide type, greedy by synapses to the column, then refined). Neighbours are found
geometrically: candidate columns are built around the 49 Mi1 cells nearest the centre Mi1,
each column is placed at the median anchor position of its members (projected onto the
local medulla surface), and the nearest distinct columns within 14 um form the ring. Finally all columns are refined
jointly so that no neuron belongs to two columns.
"""
import json

import numpy as np
import pandas as pd

SYN_THRESHOLD = 5
SEED = 720575940626290172  # centre Mi1 (same as the single-column experiments)
TYPES = ["Mi1", "L1", "L5", "Mi9", "Mi4", "L2", "L3", "C3", "Tm3", "T4a", "T4b", "T4c", "T4d",
         "C2", "Tm1", "Tm2", "Tm9", "Tm4", "Tm20", "T1", "L4", "R7", "R8",
         "T2", "T2a", "T3", "T5a", "T5b", "T5c", "T5d"] + ["R1-6"] * 6
POS_TYPES = {"Mi1", "Mi4", "Mi9", "C2", "C3", "T1", "L1", "L2", "L3", "L4", "L5",
             "Tm1", "Tm2", "Tm9", "Tm20", "Tm3", "Tm4"}

ann = pd.read_csv("data/neuron_annotations_v2.1.0.tsv.gz", sep="\t", low_memory=False)
right = ann[(ann.side == "right") & ann.cell_type.notna()]
pos = dict(zip(right.root_id, right[["pos_x", "pos_y", "pos_z"]].to_numpy(float) * [4, 4, 40] / 1000))
cands = {t: set(right.root_id[right.cell_type == t]) for t in set(TYPES)}

con = pd.read_feather("data/proofread_connections_783.feather",
                      columns=["pre_pt_root_id", "post_pt_root_id", "syn_count"])
ids = set(right.root_id)
con = con[con.pre_pt_root_id.isin(ids) & con.post_pt_root_id.isin(ids)]
pair = con.groupby(["pre_pt_root_id", "post_pt_root_id"]).syn_count.sum()
und = pair.add(pair.swaplevel().rename_axis(pair.index.names), fill_value=0)
nbr = {}
for (a, b), w in und.items():
    nbr.setdefault(a, {})[b] = w


def score(n, members):
    nb = nbr.get(n, {})
    return sum(nb.get(m, 0) for m in members)


def pick(t, members, exclude):
    best = max(((score(n, members), n) for n in cands[t] - exclude), default=(0, None))
    return best[1]


def build(seed, exclude=frozenset(), slots=None, sweeps=10):
    """Greedy + refinement; `exclude` = neurons owned by other columns."""
    if slots is None:
        slots = [("Mi1", seed)]
        for t in TYPES:
            mem = [n for _, n in slots]
            slots.append((t, pick(t, mem, set(mem) | exclude)))
    for _ in range(sweeps):
        changed = 0
        for i in range(1, len(slots)):
            t, n = slots[i]
            others = [m for j, (_, m) in enumerate(slots) if j != i]
            nn = pick(t, others, set(others) | exclude)
            if nn != n:
                slots[i] = (t, nn)
                changed += 1
        if not changed:
            break
    return slots


def centre(slots):
    return np.median([pos[n] for t, n in slots if t in POS_TYPES], axis=0)


# --- candidate neighbour columns
mi1 = right[right.cell_type == "Mi1"].root_id.to_numpy()
P = np.array([pos[m] for m in mi1])
near = mi1[np.argsort(np.linalg.norm(P - pos[SEED], axis=1))[:50]]
cols = {m: build(m) for m in near}
C = np.array([centre(cols[m]) for m in near])
mu = C.mean(0)
_, _, Vt = np.linalg.svd(C - mu)
Q = (C - C[0]) @ Vt[:2].T  # 2D coordinates on the medulla surface, centre at origin
d = np.linalg.norm(Q, axis=1)
ang = np.degrees(np.arctan2(Q[:, 1], Q[:, 0]))
members = [{n for _, n in cols[m]} for m in near]
# ring: nearest candidates that (a) are not the same column seen from a second Mi1
# (member overlap <30% with every accepted column), (b) sit >=6 um from accepted columns,
# (c) are >=40 deg apart in angle around the centre
ring = []
for i in np.argsort(d)[1:]:
    if d[i] > 14:  # beyond the first ring (next distinct columns start at ~16 um)
        break
    acc = [0] + ring
    if any(len(members[i] & members[j]) / len(members[i]) > 0.3 for j in acc):
        continue
    if any(np.linalg.norm(Q[i] - Q[j]) < 6 for j in acc):
        continue
    if any(abs((ang[i] - ang[j] + 180) % 360 - 180) < 40 for j in ring):
        continue
    ring.append(i)
    if len(ring) == 6:
        break
print("ring distances (um):", d[ring].round(1))
print("ring angles (deg):", np.sort(ang[ring]).round(0))

# --- joint refinement of all columns with exclusive membership
seeds = [near[0]] + [near[i] for i in ring]
patch = [cols[s] for s in seeds]
for sweep in range(10):
    before = [list(s) for s in patch]
    for c in range(len(seeds)):
        others = {n for k, s in enumerate(patch) if k != c for _, n in s}
        # drop any slot now owned by another column, then refine
        sl = [(t, n if n not in others else None) for t, n in patch[c]]
        sl = [(t, n if n is not None else pick(t, [m for _, m in sl if m], others)) for t, n in sl]
        patch[c] = build(seeds[c], exclude=others, slots=sl)
    if patch == before:
        break
print("joint refinement sweeps:", sweep + 1)
assert len({n for s in patch for _, n in s}) == sum(len(s) for s in patch), "overlap"

rows = []
for c, sl in enumerate(patch):
    xy = (centre(sl) - C[0]) @ Vt[:2].T
    for i, (t, n) in enumerate(sl):
        others = [m for j, (_, m) in enumerate(sl) if j != i]
        rows.append(dict(column=c, cell_type=t, root_id=n, col_x=xy[0], col_y=xy[1],
                         syn_to_column=int(score(n, others))))
neu = pd.DataFrame(rows)
# FAFB's lamina is incomplete: keep only R1-6 that synapse onto their own cartridge
neu = neu[(neu.cell_type != "R1-6") | (neu.syn_to_column >= SYN_THRESHOLD)].reset_index(drop=True)
# normalise column coordinates so the mean centre-to-neighbour spacing is 1
ring_xy = neu[neu.column > 0].groupby("column")[["col_x", "col_y"]].first().to_numpy()
spacing = np.linalg.norm(ring_xy, axis=1).mean()
neu[["col_x", "col_y"]] /= spacing

mset = set(neu.root_id)
e = pair.reset_index()
e = e[e.pre_pt_root_id.isin(mset) & e.post_pt_root_id.isin(mset) & (e.syn_count >= SYN_THRESHOLD)]
top_nt = right.set_index("root_id").top_nt
photo = set(neu.root_id[neu.cell_type.isin(["R1-6", "R7", "R8"])])
e["sign"] = [(-1 if (top_nt.get(p) in ("gaba", "glutamate") or p in photo) else 1)
             for p in e.pre_pt_root_id]
colof = dict(zip(neu.root_id, neu.column))
e["inter_column"] = [colof[a] != colof[b] for a, b in zip(e.pre_pt_root_id, e.post_pt_root_id)]
neu["top_nt"] = neu.root_id.map(top_nt)
neu.to_csv("patch_neurons.csv", index=False)
e.to_csv("patch_edges.csv", index=False)

summary = dict(
    n_neurons=len(neu), n_edges=int(len(e)), n_inter_column_edges=int(e.inter_column.sum()),
    n_synapses=int(e.syn_count.sum()),
    neurons_per_column=neu.groupby("column").size().tolist(),
    R1_6_per_column=neu[neu.cell_type == "R1-6"].groupby("column").size().reindex(range(len(seeds)), fill_value=0).tolist(),
    column_xy=neu.groupby("column")[["col_x", "col_y"]].first().round(2).values.tolist(),
    spacing_um=round(float(spacing), 2),
    centre_column_matches_single_column=sorted(neu.root_id[neu.column == 0])
    == sorted(pd.read_csv("column_neurons.csv").root_id),
)
json.dump(summary, open("patch_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))

"""Extract one retinotopic column of the right optic lobe from the FlyWire v783 connectome.

A column = one neuron of every "column-wide" cell type (types with ~1 cell per ommatidium),
spanning retina (R1-6, R7, R8) -> lamina (L1-L5) -> medulla (Mi, Tm, C, T1)
-> lobula (Tm, T2, T3, T5) -> lobula plate (T4, T5).

Assignment (connectivity-based, in the spirit of Matsliah et al. 2024):
  1. seed = the Mi1 nearest the centre of the right eye (median Mi1 position)
  2. greedily add, per type, the unassigned neuron with the most synapses (both directions)
     onto the current column members
  3. refine: re-pick every slot given all other members until nothing changes
"""
import json
import numpy as np
import pandas as pd

SYN_THRESHOLD = 5  # FlyWire/Codex standard threshold for a connection

# order matters only for the initial greedy pass (strongly coupled types first)
COLUMN_TYPES = [
    "L1", "L5", "Mi9", "Mi4", "L2", "L3", "C3", "Tm3", "T4a", "T4b", "T4c", "T4d",
    "C2", "Tm1", "Tm2", "Tm9", "Tm4", "Tm20", "T1", "L4", "R7", "R8",
    "T2", "T2a", "T3", "T5a", "T5b", "T5c", "T5d",
] + ["R1-6"] * 6  # a lamina cartridge receives from six R1-6 (neural superposition)

ann = pd.read_csv("data/neuron_annotations_v2.1.0.tsv.gz", sep="\t", low_memory=False)
right = ann[(ann.side == "right") & ann.cell_type.notna()]
type_of = dict(zip(right.root_id, right.cell_type))

con = pd.read_feather("data/proofread_connections_783.feather",
                      columns=["pre_pt_root_id", "post_pt_root_id", "neuropil", "syn_count",
                               "gaba_avg", "ach_avg", "glut_avg"])
ids = set(right.root_id)
con = con[con.pre_pt_root_id.isin(ids) & con.post_pt_root_id.isin(ids)]
pair = con.groupby(["pre_pt_root_id", "post_pt_root_id"]).syn_count.sum()
undirected = pair.add(pair.swaplevel().rename_axis(pair.index.names), fill_value=0)
neighbors = {}
for (a, b), w in undirected.items():
    neighbors.setdefault(a, {})[b] = w

# --- seed: central Mi1
mi1 = right[right.cell_type == "Mi1"]
pos = mi1[["pos_x", "pos_y", "pos_z"]].to_numpy(float)
seed = int(mi1.root_id.iloc[np.argmin(np.linalg.norm(pos - np.median(pos, 0), axis=1))])

cands = {t: set(right.root_id[right.cell_type == t]) for t in set(COLUMN_TYPES) | {"Mi1"}}


def score(nid, members):
    nb = neighbors.get(nid, {})
    return sum(nb.get(m, 0) for m in members)


def best(t, members, exclude):
    scored = sorted(((score(n, members), n) for n in cands[t] - exclude), reverse=True)
    return scored[0], (scored[1][0] if len(scored) > 1 else 0)


slots = [("Mi1", seed)]
for t in COLUMN_TYPES:
    members = [n for _, n in slots]
    (s, n), _ = best(t, members, set(members))
    slots.append((t, n))

for sweep in range(10):
    changed = 0
    for i, (t, n) in enumerate(slots):
        if i == 0:
            continue  # keep seed fixed
        others = [m for j, (_, m) in enumerate(slots) if j != i]
        (s, nn), _ = best(t, others, set(others))
        if nn != n:
            slots[i] = (t, nn)
            changed += 1
    print(f"refine sweep {sweep}: {changed} changes")
    if not changed:
        break

members = [n for _, n in slots]
report = []
for i, (t, n) in enumerate(slots):
    others = [m for j, (_, m) in enumerate(slots) if j != i]
    (s, _), second = best(t, others, set(others) - {n})
    report.append(dict(cell_type=t, root_id=n, syn_to_column=int(score(n, others)),
                       runner_up=int(second)))
rep = pd.DataFrame(report)
# FAFB's lamina is incomplete: keep only R1-6 that actually synapse onto this cartridge
rep = rep[(rep.cell_type != "R1-6") | (rep.syn_to_column >= SYN_THRESHOLD)].reset_index(drop=True)
members = rep.root_id.tolist()
print(rep.to_string())

# --- column subgraph
mset = set(members)
sub = con[con.pre_pt_root_id.isin(mset) & con.post_pt_root_id.isin(mset)]
neuropils = sub.groupby("neuropil").syn_count.sum().sort_values(ascending=False)
edges = sub.groupby(["pre_pt_root_id", "post_pt_root_id"]).syn_count.sum().reset_index()
edges = edges[edges.syn_count >= SYN_THRESHOLD]

# sign by Dale's law from predicted NT of presynaptic neuron (GABA, Glu = inhibitory in fly OL)
top_nt = right.set_index("root_id").top_nt
rep["top_nt"] = rep.root_id.map(top_nt)
# photoreceptors are histaminergic (not covered by the NT predictor): inhibitory onto L cells
photoreceptor = set(rep.root_id[rep.cell_type.isin(["R1-6", "R7", "R8"])])
sign = {n: (-1 if (top_nt.get(n) in ("gaba", "glutamate") or n in photoreceptor) else 1)
        for n in members}
edges["sign"] = edges.pre_pt_root_id.map(sign)

# which neuropils each member has synapses in (pre or post), within the whole connectome
allc = pd.read_feather("data/proofread_connections_783.feather",
                       columns=["pre_pt_root_id", "post_pt_root_id", "neuropil", "syn_count"])
pre_np = allc[allc.pre_pt_root_id.isin(mset)].groupby(["pre_pt_root_id", "neuropil"]).syn_count.sum()
post_np = allc[allc.post_pt_root_id.isin(mset)].groupby(["post_pt_root_id", "neuropil"]).syn_count.sum()
rep["out_neuropils"] = rep.root_id.map(
    lambda n: ",".join(k for k, v in pre_np.get(n, pd.Series(dtype=int)).items() if v >= 20))
rep["in_neuropils"] = rep.root_id.map(
    lambda n: ",".join(k for k, v in post_np.get(n, pd.Series(dtype=int)).items() if v >= 20))

rep.to_csv("column_neurons.csv", index=False)
edges.to_csv("column_edges.csv", index=False)
summary = dict(
    seed_mi1=seed, n_neurons=len(members), n_edges=int(len(edges)),
    n_synapses=int(edges.syn_count.sum()),
    within_column_synapses_by_neuropil={k: int(v) for k, v in neuropils.items()},
    n_recurrent_pairs=int(len(set(zip(edges.pre_pt_root_id, edges.post_pt_root_id))
                              & set(zip(edges.post_pt_root_id, edges.pre_pt_root_id))) // 2),
)
json.dump(summary, open("column_summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))

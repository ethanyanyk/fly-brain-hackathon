"""Retinotopic patch of the right optic lobe: every column-assigned neuron (Matsliah et al. 2024,
Codex column_assignment) in the 127 columns within hex distance 6 of column 424, plus all their
connections with >= 5 synapses (FlyWire v783).

Hex coordinates (p, q): neighbours differ by (+-1,0), (0,+-1), (1,1), (-1,-1); Cartesian position
= p*(1,0) + q*(-1/2, sqrt(3)/2), so neighbouring columns are 1 unit apart.
"""
import json

import numpy as np
import pandas as pd

CENTRE, RADIUS, SYN_THRESHOLD = 424, 6, 5

ca = pd.read_csv("data/codex/column_assignment.csv.gz")
ca = ca[ca.hemisphere == "right"]
cols = ca.groupby("column_id")[["p", "q"]].first()
c0 = cols.loc[CENTRE].to_numpy(float)
d = cols[["p", "q"]].to_numpy(float) - c0
hexdist = (np.abs(d[:, 0]) + np.abs(d[:, 1]) + np.abs(d[:, 0] - d[:, 1])) / 2
keep_cols = cols.index[hexdist <= RADIUS]
neu = ca[ca.column_id.isin(keep_cols)].copy()
dp, dq = neu.p - c0[0], neu.q - c0[1]
neu["pos_x"] = dp - 0.5 * dq
neu["pos_y"] = dq * np.sqrt(3) / 2

ann = pd.read_csv("data/neuron_annotations_v2.1.0.tsv.gz", sep="\t", low_memory=False,
                  usecols=["root_id", "top_nt"])
neu = neu.merge(ann, on="root_id", how="left")
ids = set(neu.root_id)
con = pd.read_feather("data/proofread_connections_783.feather",
                      columns=["pre_pt_root_id", "post_pt_root_id", "syn_count"])
con = con[con.pre_pt_root_id.isin(ids) & con.post_pt_root_id.isin(ids)]
e = con.groupby(["pre_pt_root_id", "post_pt_root_id"]).syn_count.sum().reset_index()
e = e[(e.syn_count >= SYN_THRESHOLD) & (e.pre_pt_root_id != e.post_pt_root_id)]
nt = dict(zip(neu.root_id, neu.top_nt))
photo = set(neu.root_id[neu.type.isin(["R7", "R8"])])  # histaminergic -> inhibitory
e["sign"] = [-1 if (nt.get(p) in ("gaba", "glutamate") or p in photo) else 1 for p in e.pre_pt_root_id]
colof = dict(zip(neu.root_id, neu.column_id))
e["inter_column"] = [colof[a] != colof[b] for a, b in zip(e.pre_pt_root_id, e.post_pt_root_id)]

neu.to_csv("bigpatch_neurons.csv", index=False)
e.to_csv("bigpatch_edges.csv", index=False)
summary = dict(columns=int(len(keep_cols)), neurons=int(len(neu)), cell_types=int(neu.type.nunique()),
               connections=int(len(e)), inter_column=int(e.inter_column.sum()),
               synapses=int(e.syn_count.sum()), inhibitory_fraction=round(float((e.sign < 0).mean()), 3))
json.dump(summary, open("bigpatch_summary.json", "w"), indent=1)
print(summary)

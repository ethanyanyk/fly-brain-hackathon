#!/bin/sh
# Download the public FlyWire v783 files and MNIST into data/ (about 0.9 GB).
set -e
mkdir -p data/codex
curl -L -o data/proofread_connections_783.feather \
  "https://zenodo.org/records/10676866/files/proofread_connections_783.feather?download=1"
curl -L -o data/neuron_annotations_v2.1.0.tsv.gz \
  "https://zenodo.org/records/21549559/files/neuron_annotations_flywire_v2.1.0.tsv.gz?download=1"
curl -L -o data/codex/column_assignment.csv.gz \
  "https://storage.googleapis.com/flywire-data/codex/data/fafb/783/column_assignment.csv.gz"
python -c "from torchvision import datasets; [datasets.MNIST('data/mnist', train=t, download=True) for t in (True, False)]"

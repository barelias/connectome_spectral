"""Filesystem layout. Every path is relative to the repository root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"
RESULTS = ROOT / "results"
FIGURES = ROOT / "paper" / "figures"

CONNECTIONS = RAW / "proofread_connections_783.feather"
COUNTS_PRE = RAW / "per_neuron_neuropil_count_pre_783.feather"
COUNTS_POST = RAW / "per_neuron_neuropil_count_post_783.feather"
PROOFREAD = RAW / "proofread_root_ids_783.npy"
ANNOTATIONS = RAW / "Supplemental_file1_neuron_annotations.tsv"

for _p in (CACHE, RESULTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

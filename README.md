# Wiring without coordinates

Spectral clustering of the *Drosophila melanogaster* whole-brain connectome (FlyWire v783):
how much of the brain's neuropil anatomy can be recovered from **who connects to whom**,
with no spatial information at all?

Follow-up to [barelias/fly_brain](https://github.com/barelias/fly_brain), where clustering
per-neuron *feature vectors* recovered neuropils only from position features, while
aggregated connectivity features failed (ARI < 0.15). Here the graph itself is clustered.

## Contents

```
src/spectral_connectome/
  data.py          FlyWire loading, neuron graph (summed over neuropils, >=5 synapses, log1p), labels
  spectral.py      matrix-free regularized spectral clustering (NJW + tau) and DI-SIM co-clustering
  baselines.py     Louvain, k-means / Ward / HDBSCAN on positions, kNN affinity, wiring/space blend
  metrics.py       ARI, NMI, silhouette, Davies-Bouldin, modularity, conductance
  run.py           experiment stages E0-E6 -> results/
  figures.py       paper figures -> paper/figures/
tests/             spectral code vs dense eigendecomposition and planted partitions
paper/             LaTeX source (arXiv template) and compiled PDF
slides/            presentation
results/           CSV/JSON outputs of every stage (versioned)
```

## Reproducing

Requires [uv](https://docs.astral.sh/uv/) and ~1.2 GB of data.

```bash
uv sync
uv run pytest -q                       # checks of the spectral implementation

# data (FlyWire v783, Zenodo 10.5281/zenodo.10676866 + Schlegel et al. annotations)
mkdir -p data/raw && cd data/raw
Z=https://zenodo.org/api/records/10676866/files
for f in proofread_connections_783.feather per_neuron_neuropil_count_pre_783.feather \
         per_neuron_neuropil_count_post_783.feather proofread_root_ids_783.npy; do
  curl -L -o $f $Z/$f/content; done
curl -L -O https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/supplemental_files/Supplemental_file1_neuron_annotations.tsv
cd ../..

# experiments (about 1 h on a laptop; each stage caches to data/cache/)
for s in stats sym central disim hybrid stability baselines hemisphere; do
  uv run python -m spectral_connectome.run $s; done
uv run python -m spectral_connectome.figures

# paper
cd paper && tectonic main.tex
cd ../slides && tectonic slides.tex
```

| Stage | What it does | Output |
|---|---|---|
| `stats` | graph statistics, degree distributions | `e0_graph_stats.json` |
| `sym` | symmetric regularized spectral clustering, tau x k grid; label-free selection of tau (max modularity) and k (eigengap) | `e1_symmetric.csv`, `e1_spectra.json`, `e1_selection.json` |
| `central` | same, on the central-brain subgraph only | `e6_central.csv` |
| `disim` | directed co-clustering: sending / receiving / joint | `e2_disim.csv` |
| `hybrid` | blend of wiring graph and spatial kNN graph, alpha in [0, 1] | `e3_hybrid.csv` |
| `stability` | 80% edge resampling and k-means seeds | `e5_stability.csv` |
| `baselines` | Louvain on the graph; k-means, Ward, HDBSCAN on positions | `e4_baselines.csv` |
| `hemisphere` | sided vs side-agnostic central labels, left/right purity of clusters | `e7_hemisphere.csv` |

Stage numbers in file names follow the order in which they were written; the paper's
Section 7 maps them to the experiments E0-E7 of the text.

## Main results

| | ARI |
|---|---|
| Wiring only, label-free model selection (tau = 0.03 mean degree, k = 7) vs 24 neuropil groups | **0.95** |
| Same embedding, k = 3, vs central brain / left optic lobe / right optic lobe | **0.96** |
| Directed joint embedding (DI-SIM), k = 3, same reference | **0.99** |
| k-means on neuron positions, k = 3, same reference | 0.65 |
| Stability: 20% of connections deleted, vs full-graph partition | 0.98 |

Without regularization the method collapses into one cluster holding 99.8% of the neurons,
which nonetheless gets a silhouette of 0.99. See `paper/main.pdf`.

## Data

FlyWire Whole-brain Connectome, v783: Dorkenwald et al., *Nature* 634:124 (2024);
annotations: Schlegel et al., *Nature* 634:139 (2024). Data are not redistributed here.

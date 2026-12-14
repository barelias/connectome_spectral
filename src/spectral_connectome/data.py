"""Loading the FlyWire v783 release and building the neuron graph.

The graph deliberately carries *no spatial information*: the per-neuropil
connection table is summed over neuropils, so an edge only says "neuron i
makes w synapses onto neuron j". Any anatomical structure recovered from it
must come from the wiring pattern alone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.feather as feather
import scipy.sparse as sp

from . import paths
from .neuropil_groups import map_to_group


def _pick(cols, *cands):
    low = {c.lower(): c for c in cols}
    for c in cands:
        if c in low:
            return low[c]
    for c in cands:
        for lc, orig in low.items():
            if c in lc:
                return orig
    raise KeyError(f"none of {cands} in {list(cols)}")


def _cached(name, build):
    f = paths.CACHE / name
    if f.exists():
        return pd.read_parquet(f)
    df = build()
    df.to_parquet(f)
    return df


# --------------------------------------------------------------------- raw tables

def proofread_ids() -> np.ndarray:
    # the .npy is uint64; isin() against int64 silently fails on large ids
    return np.load(paths.PROOFREAD).astype(np.int64)


def annotations() -> pd.DataFrame:
    """Neuron annotations (Schlegel et al., 2024) restricted to proofread ids."""
    def build():
        ann = pd.read_csv(paths.ANNOTATIONS, sep="\t", low_memory=False)
        ann = ann.dropna(subset=["root_id"]).drop_duplicates("root_id")
        ann["root_id"] = ann["root_id"].astype(np.int64)
        ann = ann.set_index("root_id")
        ann = ann[ann.index.isin(proofread_ids())]
        keep = [c for c in ("super_class", "side", "cell_class", "cell_type",
                            "flow", "nerve", "top_nt",
                            "pos_x", "pos_y", "pos_z",
                            "soma_x", "soma_y", "soma_z") if c in ann.columns]
        return ann[keep].astype({c: "string" for c in keep if not c.startswith(("pos_", "soma_"))})
    return _cached("annotations.parquet", build)


def edges() -> pd.DataFrame:
    """Directed neuron->neuron edges, synapse counts summed over neuropils."""
    def build():
        names = feather.read_table(paths.CONNECTIONS, memory_map=True).schema.names
        pre, post = _pick(names, "pre_pt_root_id"), _pick(names, "post_pt_root_id")
        syn = _pick(names, "syn_count")
        E = feather.read_table(paths.CONNECTIONS, columns=[pre, post, syn]).to_pandas()
        E.columns = ["pre", "post", "w"]
        E = E[E["pre"] != E["post"]]
        E = E.groupby(["pre", "post"], as_index=False, sort=False)["w"].sum()
        E[["pre", "post"]] = E[["pre", "post"]].astype(np.int64)
        E["w"] = E["w"].astype(np.float32)
        return E
    return _cached("edges.parquet", build)


def neuropil_matrix() -> pd.DataFrame:
    """Neuron x neuropil synapse counts (pre + post). Used only for labels."""
    def build():
        def long(path):
            df = feather.read_feather(path)
            rid = _pick(df.columns, "pre_pt_root_id", "post_pt_root_id", "root_id")
            npl = _pick(df.columns, "neuropil", "region")
            cnt = _pick(df.columns, "count", "syn_count")
            out = df[[rid, npl, cnt]].copy()
            out.columns = ["root_id", "neuropil", "syn"]
            return out[out["syn"] > 0]
        L = pd.concat([long(paths.COUNTS_PRE), long(paths.COUNTS_POST)])
        L["root_id"] = L["root_id"].astype(np.int64)
        L = L[L["root_id"].isin(proofread_ids())]   # the release also counts unproofread fragments
        L = L.groupby(["root_id", "neuropil"])["syn"].sum().reset_index()
        M = L.pivot(index="root_id", columns="neuropil", values="syn").fillna(0.0)
        M.columns = M.columns.astype(str)
        return M
    return _cached("neuropil_matrix.parquet", build)


# --------------------------------------------------------------------- labels

def clear_super_class(super_class: pd.Series, side: pd.Series) -> pd.Series:
    """{central, optic_left, optic_right}; NaN for every other neuron."""
    sc = super_class.astype(str).str.lower()
    sd = side.astype(str).str.lower()
    out = pd.Series(np.nan, index=sc.index, dtype=object)
    out[sc == "central"] = "central"
    out[(sc == "optic") & sd.isin(["left", "l"])] = "optic_left"
    out[(sc == "optic") & sd.isin(["right", "r"])] = "optic_right"
    return out


def dominant_neuropil(M: pd.DataFrame, threshold: float = 0.5) -> pd.Series:
    """Neuropil holding >= threshold of a neuron's synapses, else NaN."""
    P = M.div(M.sum(axis=1).replace(0, 1), axis=0)
    dom = P.idxmax(axis=1).astype(object)
    dom[P.max(axis=1) < threshold] = np.nan
    return dom


def labels(index: pd.Index) -> pd.DataFrame:
    """Reference labels, aligned to `index` (NaN = no reference).

    `central_group` is `neuropil_group` with the two optic lobes removed: the
    optic lobes hold ~75% of the labeled neurons and dominate ARI, so this
    stricter reference measures resolution inside the central brain.
    """
    ann = annotations().reindex(index)
    npl = dominant_neuropil(neuropil_matrix()).reindex(index)
    grp = map_to_group(npl)
    return pd.DataFrame({
        "super_class": ann["super_class"].astype(object),
        "clear_super_class": clear_super_class(ann["super_class"], ann["side"]),
        "neuropil": npl,
        "neuropil_group": grp,
        "central_group": grp.where(~grp.astype(str).str.startswith("Optic_Lobe")),
    }, index=index)


# --------------------------------------------------------------------- graph

class Graph:
    """Directed weighted connectome on the largest weakly connected component.

    A[i, j] = transform(synapses from i onto j). `ids[i]` is the root_id.
    """

    def __init__(self, A: sp.csr_matrix, ids: np.ndarray):
        self.A = A
        self.ids = ids
        self.index = pd.Index(ids, name="root_id")

    @property
    def n(self):
        return self.A.shape[0]

    def symmetric(self) -> sp.csr_matrix:
        return ((self.A + self.A.T) * 0.5).tocsr()


def build_graph(weight: str = "log1p", min_syn: int = 5) -> Graph:
    """Build the graph over proofread neurons that have annotations.

    min_syn: synapse threshold defining a connection (5, as in Dorkenwald et al. 2024).
    weight: 'log1p' (default; tames the heavy-tailed synapse counts),
            'raw' or 'binary'.
    """
    E = edges()
    if min_syn:
        E = E[E["w"] >= min_syn]
    ann_ids = annotations().index
    E = E[E["pre"].isin(ann_ids) & E["post"].isin(ann_ids)]
    ids = np.unique(np.concatenate([E["pre"].values, E["post"].values]))
    pos = pd.Series(np.arange(len(ids)), index=ids)
    i, j = pos[E["pre"].values].values, pos[E["post"].values].values
    w = {"log1p": np.log1p, "raw": lambda x: x, "binary": np.ones_like}[weight](E["w"].values)
    A = sp.csr_matrix((w.astype(np.float64), (i, j)), shape=(len(ids), len(ids)))

    ncomp, comp = sp.csgraph.connected_components(A, directed=True, connection="weak")
    if ncomp > 1:
        keep = comp == np.bincount(comp).argmax()
        A, ids = A[keep][:, keep].tocsr(), ids[keep]
    return Graph(A, ids)


def positions(index: pd.Index, which: str = "pos") -> np.ndarray:
    """Annotation anchor ('pos', a point on the arbor) or soma coordinates, in nm."""
    ann = annotations().reindex(index)
    X = ann[[f"{which}_x", f"{which}_y", f"{which}_z"]].astype(float)
    return X.fillna(X.median()).to_numpy()

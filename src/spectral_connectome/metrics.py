"""Validation criteria: external (ARI, NMI), internal geometric (silhouette,
Davies-Bouldin) and internal graph-based (modularity, conductance)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import (adjusted_rand_score, davies_bouldin_score,
                             normalized_mutual_info_score, silhouette_score)


def external(labels: np.ndarray, truth: pd.DataFrame) -> dict:
    """ARI/NMI against every column of `truth`; NaN references are skipped."""
    out = {}
    labels = np.asarray(labels)
    for name in truth.columns:
        t = truth[name].to_numpy()
        m = pd.notna(t) & (labels >= 0)
        if m.sum() < 2 or len(set(t[m])) < 2:
            out[f"ARI_{name}"] = out[f"NMI_{name}"] = np.nan
            continue
        out[f"ARI_{name}"] = adjusted_rand_score(t[m], labels[m])
        out[f"NMI_{name}"] = normalized_mutual_info_score(t[m], labels[m])
    return out


def internal(X: np.ndarray, labels: np.ndarray, sample: int = 20_000, seed: int = 0) -> dict:
    labels = np.asarray(labels)
    m = labels >= 0
    X, labels = X[m], labels[m]
    if len(set(labels)) < 2:
        return {"silhouette": np.nan, "davies_bouldin": np.nan}
    return {
        "silhouette": silhouette_score(X, labels, sample_size=min(sample, len(X)),
                                       random_state=seed),
        "davies_bouldin": davies_bouldin_score(X, labels),
    }


def graph_quality(A: sp.spmatrix, labels: np.ndarray) -> dict:
    """Newman-Girvan modularity and mean/median conductance on a symmetric graph."""
    labels = np.asarray(labels)
    m = labels >= 0
    A = sp.csr_matrix(A)[m][:, m]
    lab = np.unique(labels[m], return_inverse=True)[1]
    k = lab.max() + 1
    H = sp.csr_matrix((np.ones(len(lab)), (np.arange(len(lab)), lab)), shape=(len(lab), k))
    vol_total = A.sum()
    vol = np.asarray(H.T @ A.sum(axis=1)).ravel()
    within = (H.T @ A @ H).diagonal()
    Q = float(np.sum(within / vol_total - (vol / vol_total) ** 2))
    cut = vol - within
    cond = cut / np.maximum(np.minimum(vol, vol_total - vol), 1e-12)
    return {"modularity": Q, "conductance_mean": float(cond.mean()),
            "conductance_median": float(np.median(cond)),
            "coverage": float(within.sum() / vol_total)}


def cluster_sizes(labels) -> dict:
    sizes = np.bincount(np.asarray(labels)[np.asarray(labels) >= 0])
    return {"k_eff": int((sizes > 0).sum()), "largest_frac": float(sizes.max() / sizes.sum()),
            "n_singleton_like": int((sizes < 10).sum())}

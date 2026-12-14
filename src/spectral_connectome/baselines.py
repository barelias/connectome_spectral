"""Baselines and the spatial affinity used in the hybrid experiment."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def louvain(A_sym: sp.spmatrix, resolution: float = 1.0, seed: int = 0) -> np.ndarray:
    """Louvain modularity communities (igraph's C implementation, multilevel)."""
    import random

    import igraph as ig
    U = sp.triu(A_sym, k=1).tocoo()
    G = ig.Graph(n=A_sym.shape[0], edges=np.column_stack([U.row, U.col]).tolist(),
                 edge_attrs={"weight": U.data.tolist()})
    random.seed(seed)
    part = G.community_multilevel(weights="weight", resolution=resolution)
    lab = np.asarray(part.membership)
    order = np.argsort(-np.bincount(lab))          # relabel by size
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    return remap[lab]


def kmeans_xyz(X: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(
        StandardScaler().fit_transform(X))


def ward_xyz(X: np.ndarray, k: int, sample: int = 20_000, seed: int = 0):
    """Ward on a random subsample (O(n^2) memory). Returns (labels, idx)."""
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(X), size=min(sample, len(X)), replace=False))
    lab = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(
        StandardScaler().fit_transform(X[idx]))
    return lab, idx


def hdbscan_xyz(X: np.ndarray, min_cluster_size: int = 200, min_samples: int = 10):
    import hdbscan
    return hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples,
                           core_dist_n_jobs=-1).fit_predict(StandardScaler().fit_transform(X))


def knn_affinity(X: np.ndarray, n_neighbors: int = 15, local_scale: int = 7) -> sp.csr_matrix:
    """Symmetric kNN graph with self-tuning Gaussian weights (Zelnik-Manor & Perona, 2004):
    w_ij = exp(-d_ij^2 / (sigma_i sigma_j)), sigma_i = distance to the local_scale-th neighbor."""
    Xs = StandardScaler().fit_transform(X)
    nn = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(Xs)
    dist, ind = nn.kneighbors(Xs)
    dist, ind = dist[:, 1:], ind[:, 1:]
    sigma = np.maximum(dist[:, local_scale - 1], 1e-12)
    w = np.exp(-dist ** 2 / (sigma[:, None] * sigma[ind]))
    n = len(X)
    W = sp.csr_matrix((w.ravel(), (np.repeat(np.arange(n), n_neighbors), ind.ravel())), shape=(n, n))
    return W.maximum(W.T).tocsr()


def blend(W_graph: sp.spmatrix, W_space: sp.spmatrix, alpha: float) -> sp.csr_matrix:
    """alpha * graph + (1 - alpha) * space, each rescaled to unit mean degree
    so that alpha, not the arbitrary units of each affinity, sets the balance."""
    g = W_graph / (W_graph.sum() / W_graph.shape[0])
    s = W_space / (W_space.sum() / W_space.shape[0])
    return (alpha * g + (1 - alpha) * s).tocsr()

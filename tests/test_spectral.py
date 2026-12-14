"""Checks of the matrix-free spectral code against dense linear algebra and
planted-partition graphs."""
import numpy as np
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score

from spectral_connectome.metrics import graph_quality
from spectral_connectome.spectral import DiSim, SymmetricSpectral, eigengap_k


def sbm(sizes, p_in, p_out, seed=0, directed=False):
    rng = np.random.default_rng(seed)
    z = np.repeat(np.arange(len(sizes)), sizes)
    P = np.where(z[:, None] == z[None, :], p_in, p_out)
    A = (rng.random(P.shape) < P).astype(float)
    np.fill_diagonal(A, 0)
    if not directed:
        A = np.triu(A, 1)
        A = A + A.T
    return sp.csr_matrix(A), z


def test_eigenvalues_match_dense():
    A, _ = sbm([60, 60, 60], 0.2, 0.02, seed=1)
    tau = 3.0
    model = SymmetricSpectral(n_vectors=6, tau=tau).fit(A)
    n = A.shape[0]
    Ad = A.toarray() + tau / n
    d = Ad.sum(1)
    L = np.eye(n) - Ad / np.sqrt(np.outer(d, d))
    dense = np.sort(np.linalg.eigvalsh(L))[:6]
    assert np.allclose(model.eigvals_, dense, atol=1e-6)
    assert abs(model.eigvals_[0]) < 1e-8          # L_sym always has eigenvalue 0


def test_recovers_planted_partition_and_eigengap():
    A, z = sbm([150, 100, 80, 70], 0.15, 0.01, seed=2)
    model = SymmetricSpectral(n_vectors=10).fit(A)
    assert eigengap_k(model.eigvals_, k_max=9) == 4
    assert adjusted_rand_score(z, model.cluster(4)) > 0.95


def test_disim_separates_senders_from_receivers():
    # block 0 sends to block 1, block 1 sends to block 2, block 2 sends to block 0:
    # every block is a distinct sending AND receiving group
    rng = np.random.default_rng(3)
    z = np.repeat([0, 1, 2], 100)
    P = 0.01 + 0.2 * (z[None, :] == (z[:, None] + 1) % 3)
    A = sp.csr_matrix((rng.random(P.shape) < P).astype(float))
    m = DiSim(n_vectors=4).fit(A)
    assert adjusted_rand_score(z, m.cluster(3, "send")) > 0.95
    assert adjusted_rand_score(z, m.cluster(3, "receive")) > 0.95


def test_modularity_matches_networkx():
    import networkx as nx
    A, z = sbm([40, 40], 0.3, 0.05, seed=4)
    G = nx.from_scipy_sparse_array(A)
    comms = [set(np.where(z == c)[0]) for c in (0, 1)]
    assert np.isclose(graph_quality(A, z)["modularity"], nx.community.modularity(G, comms))

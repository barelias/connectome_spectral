"""Spectral clustering on large sparse graphs, implemented from first principles.

Two algorithms:

* ``SymmetricSpectral``: regularized Ng-Jordan-Weiss spectral clustering on
  the symmetrized graph. With ``tau > 0`` the adjacency becomes
  A_tau = A + (tau/n) 11^T (Amini et al., 2013), which never materializes:
  the rank-one term is applied inside a LinearOperator. ``tau = 0`` gives the
  plain normalized method.

* ``DiSim``: co-clustering of a directed graph (Rohe, Qing & Yu, 2016). The
  left singular vectors of O^{-1/2} A_tau P^{-1/2} group neurons by *whom
  they send to*, the right ones by *whom they receive from*.

Both reduce to an eigen/singular problem of a symmetric (or rectangular)
operator that costs O(nnz) per product, so the full 1.3e5-node connectome is
handled without forming any dense n x n matrix.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize


def _kmeans(U, k, seed=0, n_init=10):
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(U)


def default_tau(A: sp.spmatrix) -> float:
    """Average degree, the choice recommended by Qin & Rohe (2013)."""
    return float(A.sum() / A.shape[0])


@dataclass
class SymmetricSpectral:
    """Regularized normalized spectral embedding of a symmetric graph."""

    n_vectors: int = 50
    tau: float | str = "auto"
    seed: int = 0
    eigvals_: np.ndarray = field(init=False, repr=False)  # of L_sym, ascending
    U_: np.ndarray = field(init=False, repr=False)        # n x n_vectors

    def fit(self, A: sp.csr_matrix):
        n = A.shape[0]
        tau = default_tau(A) if self.tau == "auto" else float(self.tau)
        self.tau_ = tau
        d = np.asarray(A.sum(axis=1)).ravel() + tau
        s = 1.0 / np.sqrt(d)

        def mv(x):
            x = x.reshape(n, -1)
            sx = s[:, None] * x
            y = A @ sx
            if tau:
                y = y + (tau / n) * sx.sum(axis=0, keepdims=True)
            out = s[:, None] * y
            return out if out.shape[1] > 1 else out.ravel()

        M = sla.LinearOperator((n, n), matvec=mv, matmat=mv, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        mu, U = sla.eigsh(M, k=self.n_vectors, which="LA", v0=rng.standard_normal(n),
                          tol=1e-6, maxiter=20 * n)
        order = np.argsort(-mu)
        self.eigvals_ = 1.0 - mu[order]          # eigenvalues of L_sym = I - M
        self.U_ = U[:, order]
        return self

    def embedding(self, k: int) -> np.ndarray:
        """First k eigenvectors, rows projected onto the unit sphere (NJW)."""
        return normalize(self.U_[:, :k])

    def cluster(self, k: int, seed: int | None = None) -> np.ndarray:
        return _kmeans(self.embedding(k), k, seed=self.seed if seed is None else seed)


@dataclass
class DiSim:
    """Directed spectral co-clustering (DI-SIM)."""

    n_vectors: int = 50
    tau: float | str = "auto"
    seed: int = 0

    def fit(self, A: sp.csr_matrix):
        n = A.shape[0]
        tau = default_tau(A) if self.tau == "auto" else float(self.tau)
        self.tau_ = tau
        o = 1.0 / np.sqrt(np.asarray(A.sum(axis=1)).ravel() + tau)   # out-degree
        p = 1.0 / np.sqrt(np.asarray(A.sum(axis=0)).ravel() + tau)   # in-degree
        AT = A.T.tocsr()

        def mv(x):
            x = x.reshape(n, -1)
            px = p[:, None] * x
            y = A @ px + (tau / n) * px.sum(axis=0, keepdims=True)
            out = o[:, None] * y
            return out if out.shape[1] > 1 else out.ravel()

        def rmv(x):
            x = x.reshape(n, -1)
            ox = o[:, None] * x
            y = AT @ ox + (tau / n) * ox.sum(axis=0, keepdims=True)
            out = p[:, None] * y
            return out if out.shape[1] > 1 else out.ravel()

        L = sla.LinearOperator((n, n), matvec=mv, rmatvec=rmv, matmat=mv,
                               rmatmat=rmv, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        U, sv, Vt = sla.svds(L, k=self.n_vectors, v0=rng.standard_normal(n),
                             tol=1e-6, maxiter=20 * n)
        order = np.argsort(-sv)
        self.singvals_ = sv[order]
        self.U_ = U[:, order]          # sending patterns
        self.V_ = Vt[order].T          # receiving patterns
        return self

    def embedding(self, k: int, side: str = "send") -> np.ndarray:
        if side == "send":
            return normalize(self.U_[:, :k])
        if side == "receive":
            return normalize(self.V_[:, :k])
        if side == "joint":
            return np.hstack([normalize(self.U_[:, :k]), normalize(self.V_[:, :k])])
        raise ValueError(side)

    def cluster(self, k: int, side: str = "send", seed: int | None = None) -> np.ndarray:
        return _kmeans(self.embedding(k, side), k, seed=self.seed if seed is None else seed)


def eigengap_k(eigvals: np.ndarray, k_min: int = 2, k_max: int | None = None) -> int:
    """k maximizing lambda_{k+1} - lambda_k over ascending Laplacian eigenvalues."""
    lam = np.sort(eigvals)
    k_max = min(k_max or len(lam) - 1, len(lam) - 1)
    gaps = lam[k_min:k_max + 1] - lam[k_min - 1:k_max]
    return int(k_min + np.argmax(gaps))

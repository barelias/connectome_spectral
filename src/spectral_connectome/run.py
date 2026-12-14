"""Experiment runner.

    uv run python -m spectral_connectome.run stats      # E0 graph statistics
    uv run python -m spectral_connectome.run sym        # E1 symmetric spectral, tau x k
    uv run python -m spectral_connectome.run disim      # E2 directed co-clustering
    uv run python -m spectral_connectome.run hybrid     # E3 wiring/space blend
    uv run python -m spectral_connectome.run baselines  # E4 Louvain + spatial methods
    uv run python -m spectral_connectome.run stability  # E5 edge-bootstrap stability
    uv run python -m spectral_connectome.run central    # E6 central-brain subgraph
    uv run python -m spectral_connectome.run hemisphere # E7 hemispheric organization
    uv run python -m spectral_connectome.run all

Each stage writes a CSV/JSON to results/ and caches heavy arrays in data/cache/.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from . import baselines, data, metrics, paths
from .spectral import DiSim, SymmetricSpectral, eigengap_k

K_GRID = [3, 5, 10, 15, 20, 25, 30, 40, 50]
TAU_GRID = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]   # multiples of the mean degree
N_VECTORS = 60


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


_G = None


def graph():
    global _G
    if _G is None:
        log("building graph")
        _G = data.build_graph()
        log(f"graph: n={_G.n:,} nnz={_G.A.nnz:,}")
    return _G


def evaluate(name, labels, X, G, truth, **extra):
    row = {"method": name, **extra}
    row.update(metrics.cluster_sizes(labels))
    row.update(metrics.external(labels, truth))
    if X is not None:
        row.update(metrics.internal(X, labels))
    row.update(metrics.graph_quality(G.symmetric(), labels))
    return row


def sym_model(c: float, A=None, tag: str = "full"):
    """Fit (or load) the symmetric embedding with tau = c * mean degree."""
    A = graph().symmetric() if A is None else A
    key = f"{c:g}"
    f = paths.CACHE / f"sym_{tag}_tau{key}.npz"
    if f.exists():
        z = np.load(f)
        m = SymmetricSpectral(n_vectors=N_VECTORS)
        m.eigvals_, m.U_, m.tau_ = z["eigvals"], z["U"], float(z["tau"])
        return m
    dbar = A.sum() / A.shape[0]
    t0 = time.time()
    m = SymmetricSpectral(n_vectors=N_VECTORS, tau=c * dbar).fit(A)
    log(f"  eigsh tau={key}: {time.time() - t0:.0f}s")
    np.savez(f, eigvals=m.eigvals_, U=m.U_, tau=m.tau_)
    return m


# ----------------------------------------------------------------------------- E0

def stage_stats():
    G = graph()
    A = G.A
    A_raw = data.build_graph(weight="raw").A
    outdeg, indeg = np.diff(A.indptr), np.diff(A.tocsc().indptr)
    truth = data.labels(G.index)
    E = data.edges()
    stats = {
        "n_neurons": G.n,
        "n_directed_edges": int(A.nnz),
        "n_synapses_in_graph": float(A_raw.sum()),
        "n_edges_release": int(len(E)),
        "reciprocity": float(A.multiply(A.T).astype(bool).sum() / A.nnz),
        "density": A.nnz / (G.n * (G.n - 1)),
        "outdeg_median": float(np.median(outdeg)), "outdeg_max": int(outdeg.max()),
        "indeg_median": float(np.median(indeg)), "indeg_max": int(indeg.max()),
        "mean_sym_weighted_degree": float(G.symmetric().sum() / G.n),
        "label_coverage": {c: int(truth[c].notna().sum()) for c in truth},
        "label_classes": {c: int(truth[c].nunique()) for c in truth},
    }
    (paths.RESULTS / "e0_graph_stats.json").write_text(json.dumps(stats, indent=2))
    np.savez(paths.CACHE / "degrees.npz", outdeg=outdeg, indeg=indeg,
             strength=np.asarray(A_raw.sum(1)).ravel() + np.asarray(A_raw.sum(0)).ravel())
    log(json.dumps(stats, indent=2))


# ----------------------------------------------------------------------------- E1

def stage_sym():
    G = graph()
    truth = data.labels(G.index)
    rows, spectra = [], {}
    for c in TAU_GRID:
        m = sym_model(c)
        spectra[f"{c:g}"] = m.eigvals_.tolist()
        kg = eigengap_k(m.eigvals_, k_min=2, k_max=N_VECTORS - 1)
        log(f"tau={c:g}*dbar (abs {m.tau_:.2f}) eigengap k={kg}")
        for k in sorted(set(K_GRID + [kg])):
            lab = m.cluster(k)
            rows.append(evaluate("spectral_sym", lab, m.embedding(k), G, truth, tau=c,
                                 tau_abs=m.tau_, k=k, eigengap_k=kg))
            log(f"  k={k:>2} ARI(group)={rows[-1]['ARI_neuropil_group']:.3f} "
                f"ARI(central)={rows[-1]['ARI_central_group']:.3f} "
                f"Q={rows[-1]['modularity']:.3f} largest={rows[-1]['largest_frac']:.2f}")
    df = pd.DataFrame(rows)
    df.to_csv(paths.RESULTS / "e1_symmetric.csv", index=False)
    (paths.RESULTS / "e1_spectra.json").write_text(json.dumps(spectra))
    select_tau(df)


def select_tau(df=None):
    """Label-free model selection: tau maximizing the mean modularity over the
    k grid, then k from the eigengap of that tau."""
    if df is None:
        df = pd.read_csv(paths.RESULTS / "e1_symmetric.csv")
    q = df[df["k"].isin(K_GRID)].groupby("tau")["modularity"].mean()
    c = float(q.idxmax())
    k = int(df.loc[df["tau"] == c, "eigengap_k"].iloc[0])
    sel = {"tau": c, "k": k, "mean_modularity_by_tau": q.round(4).to_dict()}
    (paths.RESULTS / "e1_selection.json").write_text(json.dumps(sel, indent=2))
    log(f"selected tau={c:g}*dbar, eigengap k={k}")
    return c, k


def selection():
    f = paths.RESULTS / "e1_selection.json"
    sel = json.loads(f.read_text()) if f.exists() else None
    return (sel["tau"], sel["k"]) if sel else select_tau()


# ----------------------------------------------------------------------------- E2

def disim_model(c: float):
    f = paths.CACHE / f"disim_tau{c:g}.npz"
    if f.exists():
        z = np.load(f)
        m = DiSim(n_vectors=N_VECTORS)
        m.U_, m.V_, m.singvals_, m.tau_ = z["U"], z["V"], z["s"], float(z["tau"])
        return m
    A = graph().A
    t0 = time.time()
    m = DiSim(n_vectors=N_VECTORS, tau=c * A.sum() / A.shape[0]).fit(A)
    log(f"  svds tau={c:g}: {time.time() - t0:.0f}s")
    np.savez(f, U=m.U_, V=m.V_, s=m.singvals_, tau=m.tau_)
    return m


def stage_disim():
    G = graph()
    truth = data.labels(G.index)
    rows = []
    for c in [0.03, 0.1, 0.3, 1.0]:
        m = disim_model(c)
        for k in K_GRID:
            labs = {}
            for side in ("send", "receive", "joint"):
                labs[side] = m.cluster(k, side)
                rows.append(evaluate("disim", labs[side], m.embedding(k, side), G, truth,
                                     side=side, tau=c, k=k))
            sr = adjusted_rand_score(labs["send"], labs["receive"])
            for r in rows[-3:]:
                r["ARI_send_vs_receive"] = sr
            log(f"tau={c:g} k={k:>2} send/recv/joint ARI(group)="
                + "/".join(f"{r['ARI_neuropil_group']:.3f}" for r in rows[-3:])
                + f"  Q=" + "/".join(f"{r['modularity']:.3f}" for r in rows[-3:])
                + f"  send~recv={sr:.3f}")
    pd.DataFrame(rows).to_csv(paths.RESULTS / "e2_disim.csv", index=False)


# ----------------------------------------------------------------------------- E3

def stage_hybrid():
    G = graph()
    truth = data.labels(G.index)
    Wg = G.symmetric()
    Ws = baselines.knn_affinity(data.positions(G.index))
    c_sel, k_sel = selection()
    rows = []
    for alpha in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]:
        W = baselines.blend(Wg, Ws, alpha)
        m = SymmetricSpectral(n_vectors=N_VECTORS, tau=c_sel * W.sum() / W.shape[0]).fit(W)
        for k in sorted({3, k_sel, 10, 25}):
            lab = m.cluster(k)
            r = evaluate("hybrid", lab, m.embedding(k), G, truth, alpha=alpha, k=k)
            r["modularity_space"] = metrics.graph_quality(Ws, lab)["modularity"]
            rows.append(r)
            log(f"alpha={alpha:.2f} k={k:>2} ARI(group)={r['ARI_neuropil_group']:.3f} "
                f"ARI(clear)={r['ARI_clear_super_class']:.3f} Q_graph={r['modularity']:.3f}")
    pd.DataFrame(rows).to_csv(paths.RESULTS / "e3_hybrid.csv", index=False)


# ----------------------------------------------------------------------------- E4

def stage_baselines():
    G = graph()
    truth = data.labels(G.index)
    X = data.positions(G.index)
    rows = []
    A = G.symmetric()
    for res in [0.25, 0.5, 1.0, 2.0]:
        t0 = time.time()
        lab = baselines.louvain(A, resolution=res)
        rows.append(evaluate("louvain", lab, None, G, truth, resolution=res,
                             seconds=time.time() - t0))
        log(f"louvain res={res} k={rows[-1]['k_eff']} ARI(group)={rows[-1]['ARI_neuropil_group']:.3f}")
    for k in (3, 10, 25):
        rows.append(evaluate("kmeans_xyz", baselines.kmeans_xyz(X, k), None, G, truth, k=k))
        lab, idx = baselines.ward_xyz(X, k)
        full = np.full(G.n, -1)
        full[idx] = lab
        rows.append(evaluate("ward_xyz_20k", full, None, G, truth, k=k))
        log(f"xyz k={k} kmeans ARI(group)={rows[-2]['ARI_neuropil_group']:.3f} "
            f"ward={rows[-1]['ARI_neuropil_group']:.3f}")
    lab = baselines.hdbscan_xyz(X)
    rows.append(evaluate("hdbscan_xyz", lab, None, G, truth,
                         noise_frac=float((lab < 0).mean())))
    log(f"hdbscan k={rows[-1]['k_eff']} noise={rows[-1]['noise_frac']:.2f}")
    pd.DataFrame(rows).to_csv(paths.RESULTS / "e4_baselines.csv", index=False)


# ----------------------------------------------------------------------------- E5

def stage_stability(n_boot: int = 10, keep: float = 0.8):
    """Drop (1 - keep) of the edges at random, refit, compare to the full-graph partition."""
    import scipy.sparse as sp
    G = graph()
    truth = data.labels(G.index)
    c_sel, k = selection()
    ref = sym_model(c_sel).cluster(k)
    A = G.symmetric().tocoo()
    up = A.row < A.col
    r, c, w = A.row[up], A.col[up], A.data[up]
    rng = np.random.default_rng(0)
    rows = []
    for b in range(n_boot):
        m = rng.random(len(w)) < keep
        B = sp.csr_matrix((w[m], (r[m], c[m])), shape=A.shape)
        B = (B + B.T).tocsr()
        lab = SymmetricSpectral(n_vectors=k, tau=c_sel * B.sum() / B.shape[0],
                                seed=b).fit(B).cluster(k, seed=b)
        row = {"boot": b, "keep": keep, "k": k,
               "ARI_vs_full": adjusted_rand_score(ref, lab)}
        row.update(metrics.external(lab, truth))
        rows.append(row)
        log(f"boot {b}: ARI vs full={row['ARI_vs_full']:.3f}")
    # seed-only variability on the full graph (k-means initialization)
    m = sym_model(c_sel)
    for s in range(1, 6):
        rows.append({"boot": -s, "keep": 1.0, "k": k,
                     "ARI_vs_full": adjusted_rand_score(ref, m.cluster(k, seed=s))})
    pd.DataFrame(rows).to_csv(paths.RESULTS / "e5_stability.csv", index=False)


# ----------------------------------------------------------------------------- E6

def stage_central():
    """Spectral clustering of the subgraph induced by central-brain neurons."""
    G = graph()
    truth_all = data.labels(G.index)
    keep = (truth_all["clear_super_class"] == "central").to_numpy()
    A = G.symmetric()[keep][:, keep].tocsr()
    import scipy.sparse as sp
    ncomp, comp = sp.csgraph.connected_components(A, directed=False)
    lcc = comp == np.bincount(comp).argmax()
    A = A[lcc][:, lcc].tocsr()
    idx = G.index[keep][lcc]
    sub = data.Graph(G.A[keep][:, keep][lcc][:, lcc].tocsr(), idx.to_numpy())
    truth = truth_all.loc[idx]
    log(f"central subgraph: n={sub.n:,} nnz={A.nnz:,}")
    rows, spectra = [], {}
    for c in [0.01, 0.03, 0.1, 0.3, 1.0]:
        m = sym_model(c, A=A, tag="central")
        spectra[f"{c:g}"] = m.eigvals_.tolist()
        kg = eigengap_k(m.eigvals_, k_min=2, k_max=N_VECTORS - 1)
        for k in sorted(set(K_GRID + [kg])):
            lab = m.cluster(k)
            rows.append(evaluate("spectral_sym_central", lab, m.embedding(k), sub, truth,
                                 tau=c, k=k, eigengap_k=kg))
            log(f"tau={c:g} k={k:>2} ARI(central)={rows[-1]['ARI_central_group']:.3f} "
                f"NMI(npil)={rows[-1]['NMI_neuropil']:.3f} Q={rows[-1]['modularity']:.3f}")
    pd.DataFrame(rows).to_csv(paths.RESULTS / "e6_central.csv", index=False)
    (paths.RESULTS / "e6_spectra.json").write_text(json.dumps(spectra))
    np.save(paths.CACHE / "central_idx.npy", idx.to_numpy())


# ----------------------------------------------------------------------------- E7

def stage_hemisphere():
    """Do wiring clusters respect hemispheres? Compare sided and side-agnostic
    central-brain labels, and measure each cluster's left/right purity."""
    from sklearn.metrics import normalized_mutual_info_score as nmi
    G = graph()
    T = data.labels(G.index)
    c_sel, _ = selection()
    idx = pd.Index(np.load(paths.CACHE / "central_idx.npy"))
    rows = []
    for scope, model, TT in [("full", sym_model(c_sel), T),
                             ("central", sym_model(c_sel, A=np.empty(0), tag="central"), T.loc[idx])]:
        sided = TT["central_group"]
        sideless = sided.str.replace(r"_[LR]$", "", regex=True)
        side = sided.str[-1].where(sided.str[-2] == "_")
        m = sided.notna().to_numpy()
        for k in [5, 7, 10, 15, 20, 25, 30]:
            lab = model.cluster(k)
            ct = pd.crosstab(pd.Series(lab[side.notna().to_numpy()]), side.dropna().to_numpy())
            purity = (ct.max(axis=1) / ct.sum(axis=1)).to_numpy()
            rows.append({"scope": scope, "k": k,
                         "ARI_sided": adjusted_rand_score(sided[m], lab[m]),
                         "ARI_sideless": adjusted_rand_score(sideless[m], lab[m]),
                         "NMI_sided": nmi(sided[m], lab[m]), "NMI_sideless": nmi(sideless[m], lab[m]),
                         "n_unilateral": int((purity >= 0.9).sum()),
                         "n_bilateral": int((purity < 0.7).sum()),
                         "frac_neurons_in_bilateral": float(ct.sum(axis=1)[purity < 0.7].sum() / ct.values.sum())})
            log(str({k2: (round(v, 3) if isinstance(v, float) else v) for k2, v in rows[-1].items()}))
    pd.DataFrame(rows).to_csv(paths.RESULTS / "e7_hemisphere.csv", index=False)


STAGES = {"stats": stage_stats, "sym": stage_sym, "disim": stage_disim,
          "hybrid": stage_hybrid, "baselines": stage_baselines, "stability": stage_stability,
          "central": stage_central, "hemisphere": stage_hemisphere}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=[*STAGES, "all"])
    a = p.parse_args()
    for name in (STAGES if a.stage == "all" else [a.stage]):
        log(f"=== {name}")
        STAGES[name]()


if __name__ == "__main__":
    main()

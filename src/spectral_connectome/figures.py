"""Paper figures. Run after the experiment stages:

    uv run python -m spectral_connectome.figures
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from . import data, paths
from .run import K_GRID, disim_model, graph, selection, sym_model

# categorical slots, fixed order (validated reference palette)
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAY = "#9c9c9c"
INK, INK2 = "#191919", "#666666"
SEQ = LinearSegmentedColormap.from_list(
    "blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "lines.linewidth": 2, "lines.markersize": 4,
    "savefig.dpi": 200, "savefig.bbox": "tight", "font.family": "serif",
})


def save(fig, name):
    fig.savefig(paths.FIGURES / f"{name}.pdf")
    fig.savefig(paths.FIGURES / f"{name}.png")
    plt.close(fig)
    print("wrote", name)


def R(name):
    return pd.read_csv(paths.RESULTS / name)


# --------------------------------------------------------------------------- figures

def fig_degrees():
    z = np.load(paths.CACHE / "degrees.npz")
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
    for i, (key, lab) in enumerate([("outdeg", "out-degree"), ("indeg", "in-degree")]):
        x = np.sort(z[key][z[key] > 0])
        ccdf = 1 - np.arange(len(x)) / len(x)
        ax[0].loglog(x, ccdf, color=CAT[i], label=lab)
    ax[0].set_xlabel("degree (partners with $\\geq 5$ synapses)")
    ax[0].set_ylabel("fraction of neurons $\\geq x$")
    ax[0].legend(frameon=False)
    s = np.sort(z["strength"][z["strength"] > 0])
    ax[1].loglog(s, 1 - np.arange(len(s)) / len(s), color=CAT[0])
    ax[1].set_xlabel("total synapses (in + out)")
    ax[1].set_ylabel("fraction of neurons $\\geq x$")
    save(fig, "fig_degrees")


def fig_spectra():
    sp = json.loads((paths.RESULTS / "e1_spectra.json").read_text())
    c_sel, _ = selection()
    taus = ["0", f"{c_sel:g}", "0.3", "1", "10"]
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
    for i, t in enumerate(taus):
        lam = np.array(sp[t])
        sel = t == f"{c_sel:g}"
        ax[0].plot(np.arange(1, len(lam) + 1), lam, "o-", ms=2.5, lw=2 if sel else 1.2,
                   color=CAT[i], label=f"$\\tau={t}\\,\\bar d$" + (" (selected)" if sel else ""))
        k = np.arange(2, 21)
        gaps = lam[k] - lam[k - 1]
        ax[1].plot(k, gaps, "o-", ms=2.5, lw=2 if sel else 1.2, color=CAT[i])
        kg = k[np.argmax(gaps)]
        ax[1].plot([kg], [gaps.max()], "o", ms=7, mfc="none", mec=CAT[i], mew=1.5)
    ax[0].set_xlabel("index $m$")
    ax[0].set_ylabel("$\\lambda_m(L_{\\mathrm{sym},\\tau})$")
    ax[0].legend(frameon=False, fontsize=7)
    ax[1].set_xlabel("$k$")
    ax[1].set_ylabel("eigengap $\\lambda_{k+1}-\\lambda_k$")
    ax[1].set_xticks([2, 5, 10, 15, 20])
    ax[1].set_title("open circles: eigengap choice of $k$", fontsize=8)
    save(fig, "fig_spectra")


def fig_tau_k():
    d = R("e1_symmetric.csv")
    _, k_sel = selection()
    d = d[d["k"].isin(K_GRID + [k_sel])].drop_duplicates(["tau", "k"])
    d = d[d["k"].isin(K_GRID + [k_sel])]
    taus = sorted(d["tau"].unique())
    metrics = [("ARI_neuropil_group", "ARI, neuropil group (24)"),
               ("ARI_central_group", "ARI, central-brain group (22)"),
               ("NMI_neuropil", "NMI, neuropil (70)"),
               ("modularity", "modularity $Q$ (no labels)")]
    c_sel, k_sel = selection()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharey=True)
    axes = axes.ravel()
    for ax, (m, title) in zip(axes, metrics):
        P = d.pivot(index="tau", columns="k", values=m).loc[taus]
        im = ax.imshow(P.values, cmap=SEQ, vmin=0, vmax=max(0.8, np.nanmax(P.values)),
                       aspect="auto")
        ax.set_xticks(range(len(P.columns)), P.columns)
        ax.set_yticks(range(len(taus)), [f"{t:g}" for t in taus])
        ax.set_title(title)
        ax.set_xlabel("$k$")
        ax.grid(False)
        for (r, c), v in np.ndenumerate(P.values):
            if np.isnan(v):
                continue
            ax.text(c, r, f"{v:.2f}".lstrip("0") if v >= 0 else "0", ha="center", va="center",
                    fontsize=6.5, color="white" if v > 0.5 else INK)
        if k_sel in list(P.columns):
            r0, c0 = taus.index(c_sel), list(P.columns).index(k_sel)
            ax.add_patch(plt.Rectangle((c0 - .5, r0 - .5), 1, 1, fill=False, ec=CAT[1], lw=2))
    for a in axes[::2]:
        a.set_ylabel("$\\tau / \\bar d$")
    fig.tight_layout()
    save(fig, "fig_tau_k")


def _contingency(lab, ref, order=None):
    C = pd.crosstab(pd.Series(np.asarray(ref), name="ref"), pd.Series(np.asarray(lab), name="cluster"))
    if order is not None:
        C = C.reindex([o for o in order if o in C.index])
    return C


def fig_contingency():
    G = graph()
    T = data.labels(G.index)
    c, k = selection()
    m = sym_model(c)
    for kk in sorted({5, k}):
        lab = m.cluster(kk)
        ref = T["neuropil_group"].fillna("(no dominant neuropil)")
        C = _contingency(lab, ref)
        C = C.loc[C.sum(1).sort_values(ascending=False).index]
        Cn = C.div(C.sum(1), axis=0)
        # order clusters by their dominant group for a near-diagonal layout
        cols = sorted(C.columns, key=lambda j: list(C.index).index(C[j].idxmax()))
        Cn, C = Cn[cols], C[cols]
        fig, ax = plt.subplots(figsize=(1.6 + 0.42 * kk, 5.2))
        ax.imshow(Cn.values, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
        ax.set_yticks(range(len(C)), [f"{i} ({n:,})" for i, n in zip(C.index, C.sum(1))])
        ax.set_xticks(range(len(cols)), [f"C{j}" for j in range(len(cols))])
        ax.set_xlabel("wiring cluster")
        ax.grid(False)
        for (r, cc), v in np.ndenumerate(Cn.values):
            if v >= 0.1:
                ax.text(cc, r, f"{v:.2f}".lstrip("0"), ha="center", va="center", fontsize=6,
                        color="white" if v > 0.5 else INK)
        ax.set_title(f"$\\tau={c:g}\\,\\bar d$, $k={kk}$: fraction of each group per cluster")
        save(fig, f"fig_contingency_k{kk}")


def fig_brain_map():
    """Clusters found from wiring alone, painted at the neurons' positions."""
    G = graph()
    c, k = selection()
    X = data.positions(G.index)
    for kk in sorted({5, k}):
        lab = sym_model(c).cluster(kk)
        # order clusters by size so color slots are stable
        order = np.argsort(-np.bincount(lab))
        remap = np.empty_like(order)
        remap[order] = np.arange(len(order))
        lab = remap[lab]
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(lab))
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0),
                               gridspec_kw={"width_ratios": [2.2, 1]})
        for a, (i, j, ti) in zip(ax, [(0, 1, "frontal view (x, y)"), (0, 2, "dorsal view (x, z)")]):
            cols = np.array(CAT * 3)[lab[idx]] if kk <= 8 else plt.cm.tab20(lab[idx] % 20)
            a.scatter(X[idx, i], X[idx, j], c=cols, s=0.3, alpha=0.6, linewidths=0, rasterized=True)
            a.set_title(ti)
            a.set_aspect("equal" if j == 1 else "auto")
            a.invert_yaxis()
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
            for s in a.spines.values():
                s.set_visible(False)
            if j == 1:
                for cl in range(kk):
                    med = np.median(X[lab == cl][:, [i, j]], axis=0)
                    a.annotate(f"C{cl}", med, fontsize=7, color=INK, ha="center",
                               bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
        handles = [plt.Line2D([], [], marker="o", ls="", color=CAT[i % 8], ms=5,
                              label=f"C{i} ({(lab == i).mean():.0%})") for i in range(min(kk, 8))]
        ax[1].legend(handles=handles, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
        save(fig, f"fig_brain_map_k{kk}")


def fig_embedding():
    """UMAP of the spectral embedding, colored by reference neuropil group."""
    import umap
    G = graph()
    T = data.labels(G.index)
    c, k = selection()
    m = sym_model(c)
    Z = m.embedding(max(k, 10))
    rng = np.random.default_rng(0)
    idx = rng.choice(len(Z), size=min(40_000, len(Z)), replace=False)
    fY = paths.CACHE / "umap_Y.npy"
    Y = np.load(fY) if fY.exists() else \
        umap.UMAP(n_neighbors=30, min_dist=0.2, random_state=0).fit_transform(Z[idx])
    np.save(paths.CACHE / "umap_idx.npy", idx)
    np.save(paths.CACHE / "umap_Y.npy", Y)
    ref = T["neuropil_group"].iloc[idx].fillna("none").to_numpy()
    top = pd.Series(ref).value_counts()
    top = [g for g in top.index if g != "none"][:7]
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.scatter(Y[:, 0], Y[:, 1], s=0.3, c=GRAY, alpha=0.3, linewidths=0, rasterized=True,
               label="other / none")
    for i, g in enumerate(top):
        mk = ref == g
        ax.scatter(Y[mk, 0], Y[mk, 1], s=0.4, c=CAT[i], alpha=0.7, linewidths=0, rasterized=True)
        if g.startswith("Optic"):
            med = np.median(Y[mk], axis=0)
            ax.annotate(g.replace("_", " "), med, fontsize=7, ha="center",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    handles = [plt.Line2D([], [], marker="o", ls="", ms=5, color=CAT[i], label=g.replace("_", " "))
               for i, g in enumerate(top)] + [plt.Line2D([], [], marker="o", ls="", ms=5,
                                              color=GRAY, label="other / no dominant neuropil")]
    ax.legend(handles=handles, frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"UMAP of the spectral embedding ($k={max(k, 10)}$), colored by neuropil group")
    save(fig, "fig_umap")


def fig_disim():
    d = R("e2_disim.csv")
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
    c_best = d.groupby("tau")["modularity"].mean().idxmax()
    dd = d[d["tau"] == c_best]
    for i, side in enumerate(["send", "receive", "joint"]):
        s = dd[dd["side"] == side]
        ax[0].plot(s["k"], s["ARI_neuropil_group"], "o-", color=CAT[i], label=side)
        ax[1].plot(s["k"], s["NMI_neuropil"], "o-", color=CAT[i], label=side)
    s = dd[dd["side"] == "send"]
    ax[2].plot(s["k"], s["ARI_send_vs_receive"], "o-", color=CAT[0])
    ax[0].set_ylabel("ARI, neuropil group"); ax[1].set_ylabel("NMI, neuropil")
    ax[2].set_ylabel("ARI(sending, receiving)")
    for a in ax:
        a.set_xlabel("$k$")
    ax[0].legend(frameon=False)
    fig.suptitle(f"DI-SIM, $\\tau={c_best:g}\\,\\bar d$", y=1.02, fontsize=9)
    fig.tight_layout()
    save(fig, "fig_disim")


def fig_hybrid():
    d = R("e3_hybrid.csv")
    ks = sorted(d["k"].unique())
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4), sharex=True)
    for i, k in enumerate(ks):
        s = d[d["k"] == k].sort_values("alpha")
        ax[0].plot(s["alpha"], s["ARI_neuropil_group"], "o-", color=CAT[i], label=f"$k={k}$")
        ax[1].plot(s["alpha"], s["ARI_central_group"], "o-", color=CAT[i])
        ax[2].plot(s["alpha"], s["modularity"], "o-", color=CAT[i])
    ax[0].set_ylabel("ARI, neuropil group")
    ax[1].set_ylabel("ARI, central-brain group")
    ax[2].set_ylabel("modularity on wiring graph")
    for a in ax:
        a.set_xlabel("$\\alpha$ (0 = space only, 1 = wiring only)")
    ax[0].legend(frameon=False)
    fig.tight_layout()
    save(fig, "fig_hybrid")


def fig_central():
    d = R("e6_central.csv")
    d = d[d["k"].isin(K_GRID)]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4), sharex=True)
    for i, t in enumerate(sorted(d["tau"].unique())):
        s = d[d["tau"] == t]
        ax[0].plot(s["k"], s["ARI_central_group"], "o-", color=CAT[i], label=f"{t:g}")
        ax[1].plot(s["k"], s["NMI_neuropil"], "o-", color=CAT[i])
        ax[2].plot(s["k"], s["modularity"], "o-", color=CAT[i])
    ax[0].set_ylabel("ARI, central-brain group")
    ax[1].set_ylabel("NMI, neuropil")
    ax[2].set_ylabel("modularity $Q$")
    for a in ax:
        a.set_xlabel("$k$")
    ax[0].legend(title="$\\tau/\\bar d$", frameon=False, fontsize=7, title_fontsize=7)
    fig.tight_layout()
    save(fig, "fig_central")


def fig_stability():
    d = R("e5_stability.csv")
    boot = d[d["boot"] >= 0]["ARI_vs_full"]
    seed = d[d["boot"] < 0]["ARI_vs_full"]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for i, (v, lab) in enumerate([(seed, "k-means seed"), (boot, "80% edge resample")]):
        ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.08, 0.08, len(v)),
                   v, s=14, color=CAT[0], zorder=3)
        ax.hlines(np.median(v), i - 0.25, i + 0.25, color=INK, lw=1.5)
    ax.set_xticks([0, 1], ["k-means seed", "80% edge\nresample"])
    ax.set_ylabel("ARI vs full-graph partition")
    ax.set_xlim(-0.6, 1.6)
    save(fig, "fig_stability")


def fig_methods():
    """Best ARI per method at matched granularities."""
    e1 = R("e1_symmetric.csv")
    c, _ = selection()
    e1 = e1[e1["tau"] == c]
    b = R("e4_baselines.csv")
    rows = []
    for k in (3, 10, 25):
        r = e1[e1["k"] == k]
        if len(r):
            rows.append(("RSC (wiring)", k, r.iloc[0]))
        for meth, lab in [("kmeans_xyz", "k-means (position)"), ("ward_xyz_20k", "Ward (position)")]:
            r = b[(b["method"] == meth) & (b["k"] == k)]
            if len(r):
                rows.append((lab, k, r.iloc[0]))
    lv = b[b["method"] == "louvain"]
    for _, r in lv.iterrows():
        rows.append((f"Louvain (wiring)", int(r["k_eff"]), r))
    hd = b[b["method"] == "hdbscan_xyz"]
    for _, r in hd.iterrows():
        rows.append(("HDBSCAN (position)", int(r["k_eff"]), r))
    df = pd.DataFrame([{"method": m, "k": k, **{c2: r[c2] for c2 in
                        ["ARI_neuropil_group", "ARI_central_group", "NMI_neuropil", "modularity"]}}
                       for m, k, r in rows])
    df.to_csv(paths.RESULTS / "summary_methods.csv", index=False)
    meths = list(dict.fromkeys(df["method"]))
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), sharex=True)
    for i, mth in enumerate(meths):
        s = df[df["method"] == mth].sort_values("k")
        for a, col in zip(ax, ["ARI_neuropil_group", "ARI_central_group", "modularity"]):
            a.plot(s["k"], s[col], "o-", color=CAT[i], lw=1.4, label=mth)
    from matplotlib.ticker import NullLocator, ScalarFormatter
    for a, t in zip(ax, ["ARI, neuropil group", "ARI, central-brain group", "modularity (wiring graph)"]):
        a.set_xscale("log"); a.set_xlabel("number of clusters"); a.set_title(t)
        a.set_xticks([3, 5, 10, 20, 50]); a.xaxis.set_major_formatter(ScalarFormatter())
        a.xaxis.set_minor_locator(NullLocator())
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, "fig_methods")


ALL = [fig_degrees, fig_spectra, fig_tau_k, fig_contingency, fig_brain_map, fig_disim,
       fig_hybrid, fig_central, fig_stability, fig_methods, fig_embedding]

if __name__ == "__main__":
    import sys
    names = sys.argv[1:]
    for f in ALL:
        if not names or f.__name__ in names:
            try:
                f()
            except FileNotFoundError as e:
                print("skip", f.__name__, e)

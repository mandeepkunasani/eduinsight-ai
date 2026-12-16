"""Clustering algorithms (Unit 3): K-Means, Gaussian Mixture (EM), Agglomerative Ward, PCA.

All functions take the standardised feature matrix X (n_students x 6) and return
plain-Python dictionaries that are stored in model_runs.metrics_json.

Cluster relabelling: raw cluster ids are arbitrary. After fitting, clusters are
renumbered by the mean of their standardised features (0 = lowest overall
standing), so "Cluster 0" means the same kind of group in K-Means, GMM and Ward.
This permutation does not change any metric.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture

from .preprocessing import FEATURE_KEYS, SHORT_LABELS

Progress = Callable[[int, str], None]


def _noop(p: int, m: str) -> None:  # pragma: no cover
    pass


SIL_SAMPLE = 5000  # silhouette is O(n^2); larger datasets use a fixed random sample


def evaluation_metrics(X: np.ndarray, labels: np.ndarray, random_state: int = 42) -> dict:
    n_labels = len(np.unique(labels))
    if n_labels < 2 or n_labels >= len(X):
        return {"silhouette": None, "davies_bouldin": None, "calinski_harabasz": None, "silhouette_sample_size": None}
    sample = min(len(X), SIL_SAMPLE)
    sil = silhouette_score(X, labels, sample_size=sample if sample < len(X) else None, random_state=random_state)
    return {
        "silhouette": float(sil),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
        "silhouette_sample_size": int(sample),
    }


def relabel_by_standing(X: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Renumber clusters so 0 has the lowest mean standardised score. Returns (new_labels, order)."""
    uniq = np.unique(labels)
    means = {c: X[labels == c].mean() for c in uniq}
    order = sorted(uniq, key=lambda c: means[c])
    remap = {old: new for new, old in enumerate(order)}
    return np.vectorize(remap.get)(labels).astype(int), [int(o) for o in order]


def cluster_profiles(X: np.ndarray, raw: np.ndarray, labels: np.ndarray) -> list[dict]:
    """Per-cluster size, raw-unit feature means, z-score means and a plain-language description."""
    profiles = []
    overall = raw.mean(axis=0)
    n = len(labels)
    for c in sorted(np.unique(labels)):
        mask = labels == c
        z = X[mask].mean(axis=0)
        means = raw[mask].mean(axis=0)
        hi = [SHORT_LABELS[FEATURE_KEYS[i]] for i in np.argsort(-z) if z[i] > 0.25][:3]
        lo = [SHORT_LABELS[FEATURE_KEYS[i]] for i in np.argsort(z) if z[i] < -0.25][:3]
        if hi and lo:
            desc = f"Above average in {', '.join(hi)}; below average in {', '.join(lo)}."
        elif hi:
            desc = f"Above average in {', '.join(hi)}."
        elif lo:
            desc = f"Below average in {', '.join(lo)}."
        else:
            desc = "Close to the dataset average on all six inputs."
        profiles.append({
            "cluster": int(c),
            "size": int(mask.sum()),
            "share": float(mask.sum() / n),
            "feature_means": {k: float(v) for k, v in zip(FEATURE_KEYS, means)},
            "feature_z": {k: float(v) for k, v in zip(FEATURE_KEYS, z)},
            "mean_z": float(z.mean()),
            "description": desc,
        })
    return profiles


def run_kmeans(X, raw, k=5, k_min=2, k_max=10, n_init=10, random_state=42, progress: Progress = _noop) -> dict:
    ks = list(range(k_min, max(k_max, k_min) + 1))
    sweep = []
    for i, kk in enumerate(ks):
        progress(5 + int(70 * i / len(ks)), f"Elbow sweep: fitting K-Means with k={kk}")
        km = KMeans(n_clusters=kk, n_init=n_init, random_state=random_state).fit(X)
        m = evaluation_metrics(X, km.labels_, random_state)
        sweep.append({"k": kk, "inertia": float(km.inertia_), **m})
    progress(80, f"Fitting final K-Means model with k={k}")
    km = KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit(X)
    labels, order = relabel_by_standing(X, km.labels_)
    centers = km.cluster_centers_[order]
    progress(90, "Computing evaluation metrics and cluster profiles")
    return {
        "labels": labels,
        "metrics": {
            "k": k,
            "inertia": float(km.inertia_),
            "n_iter": int(km.n_iter_),
            **evaluation_metrics(X, labels, random_state),
            "elbow": sweep,
            "centers_scaled": centers.tolist(),
            "profiles": cluster_profiles(X, raw, labels),
            "n_samples": int(len(X)),
        },
    }


def run_gmm(X, raw, n_components=5, sweep_min=1, sweep_max=10, covariance_type="full", n_init=3,
            max_iter=200, random_state=42, progress: Progress = _noop) -> dict:
    comps = list(range(sweep_min, max(sweep_max, sweep_min) + 1))
    sweep = []
    for i, c in enumerate(comps):
        progress(5 + int(65 * i / len(comps)), f"BIC/AIC sweep: fitting GMM with {c} components")
        g = GaussianMixture(n_components=c, covariance_type=covariance_type, n_init=n_init,
                            max_iter=max_iter, random_state=random_state).fit(X)
        sweep.append({"n_components": c, "bic": float(g.bic(X)), "aic": float(g.aic(X)),
                      "converged": bool(g.converged_), "n_iter": int(g.n_iter_)})
    progress(75, f"Fitting final GMM (EM) with {n_components} components")
    g = GaussianMixture(n_components=n_components, covariance_type=covariance_type, n_init=n_init,
                        max_iter=max_iter, random_state=random_state).fit(X)
    post = g.predict_proba(X)
    raw_labels = post.argmax(axis=1)
    labels, order = relabel_by_standing(X, raw_labels)
    # reorder posterior columns to match the relabelled components
    full_order = order + [c for c in range(n_components) if c not in order]
    post = post[:, full_order]
    labels = post.argmax(axis=1)
    conf = post.max(axis=1)
    progress(90, "Computing posterior summaries and metrics")
    hist, edges = np.histogram(conf, bins=10, range=(0.0, 1.0))
    return {
        "labels": labels,
        "posteriors": post,
        "metrics": {
            "n_components": n_components,
            "covariance_type": covariance_type,
            "converged": bool(g.converged_),
            "n_iter": int(g.n_iter_),
            "lower_bound": float(g.lower_bound_),
            "log_likelihood_avg": float(g.score(X)),
            "bic": float(g.bic(X)),
            "aic": float(g.aic(X)),
            "weights": g.weights_[full_order].tolist(),
            "means_scaled": g.means_[full_order].tolist(),
            **evaluation_metrics(X, labels, random_state),
            "sweep": sweep,
            "confidence": {
                "mean": float(conf.mean()), "median": float(np.median(conf)),
                "share_above_0_9": float((conf >= 0.9).mean()), "share_below_0_6": float((conf < 0.6).mean()),
                "histogram": [{"bin": f"{edges[i]:.1f}–{edges[i+1]:.1f}", "count": int(hist[i])} for i in range(10)],
            },
            "mean_posterior_by_component": post.mean(axis=0).tolist(),
            "profiles": cluster_profiles(X, raw, labels),
            "n_samples": int(len(X)),
        },
    }


def run_hierarchical(X, raw, n_clusters=5, sample_size=3000, random_state=42, progress: Progress = _noop) -> dict:
    n = len(X)
    rng = np.random.default_rng(random_state)
    idx = np.sort(rng.choice(n, size=min(sample_size, n), replace=False))
    Xs, raws = X[idx], raw[idx]
    progress(15, f"Fitting Agglomerative Clustering (Ward, Euclidean) on {len(idx)} students")
    agg = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward", metric="euclidean").fit(Xs)
    labels, _ = relabel_by_standing(Xs, agg.labels_)
    progress(55, "Building linkage matrix for dendrogram")
    Z = linkage(Xs, method="ward", metric="euclidean")
    # height at which the tree is cut into n_clusters groups
    cut = float((Z[-n_clusters, 2] + Z[-(n_clusters - 1), 2]) / 2) if n_clusters > 1 else float(Z[-1, 2])
    d = dendrogram(Z, truncate_mode="lastp", p=30, no_plot=True, color_threshold=cut)
    progress(80, "Computing evaluation metrics and profiles")
    merge_heights = Z[-30:, 2][::-1].tolist()
    return {
        "labels": labels,
        "sample_index": idx,
        "metrics": {
            "n_clusters": n_clusters,
            "sample_size": int(len(idx)),
            "population_size": int(n),
            "linkage": "ward",
            "distance": "euclidean",
            "cut_height": cut,
            **evaluation_metrics(Xs, labels, random_state),
            "dendrogram": {
                "icoord": d["icoord"], "dcoord": d["dcoord"], "ivl": d["ivl"],
                "color_list": d["color_list"], "leaves_color_list": d.get("leaves_color_list", []),
            },
            "largest_merge_heights": merge_heights,
            "profiles": cluster_profiles(Xs, raws, labels),
            "n_samples": int(len(idx)),
        },
    }


def run_pca(X, progress: Progress = _noop, random_state: int = 42) -> dict:
    progress(30, "Fitting PCA on standardised features")
    pca = PCA(n_components=X.shape[1], random_state=random_state).fit(X)
    evr = pca.explained_variance_ratio_
    progress(80, "Computing loadings and explained variance")
    return {
        "metrics": {
            "n_components": int(X.shape[1]),
            "explained_variance": pca.explained_variance_.tolist(),
            "explained_variance_ratio": evr.tolist(),
            "cumulative_variance_ratio": np.cumsum(evr).tolist(),
            "components": pca.components_.tolist(),
            "mean": pca.mean_.tolist(),
            "loadings": [
                {"feature": k, **{f"PC{j+1}": float(pca.components_[j, i]) for j in range(X.shape[1])}}
                for i, k in enumerate(FEATURE_KEYS)
            ],
            "components_for_80pct": int(np.searchsorted(np.cumsum(evr), 0.80) + 1),
            "n_samples": int(len(X)),
        }
    }


def pca_project(X: np.ndarray, metrics: dict, n: int = 2) -> np.ndarray:
    comps = np.asarray(metrics["components"])[:n]
    mean = np.asarray(metrics["mean"])
    return (X - mean) @ comps.T

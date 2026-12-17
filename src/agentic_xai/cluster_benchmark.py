"""Compare clustering alternatives in the original embedding space, offline."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import sklearn
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import normalize

from .config import PROJECT_ROOT
from .provenance import fingerprint, verify_manifest

METHODS = ("kmeans", "pca20_kmeans", "average_cosine", "complete_cosine", "ward", "centered_kmeans", "spectral_knn")
KS = tuple(range(2, 9))
SEEDS = (11, 22, 33, 44, 55, 66, 77, 88, 99, 110)
MIN_FRACTION = 0.05


def partition(x, method, k, seed=42):
    if method == "kmeans":
        return KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(x)
    if method == "pca20_kmeans":
        reduced = PCA(n_components=min(20, x.shape[1], len(x) - 1),
                      svd_solver="full").fit_transform(x)
        return KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(reduced)
    if method == "centered_kmeans":
        centered = normalize(x - x.mean(axis=0))
        return KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(centered)
    if method == "spectral_knn":
        return SpectralClustering(n_clusters=k, affinity="nearest_neighbors",
                                  n_neighbors=min(15, len(x)-1), random_state=seed,
                                  assign_labels="kmeans", n_init=20).fit_predict(x)
    if method == "ward":
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(x)
    if method in ("average_cosine", "complete_cosine"):
        return AgglomerativeClustering(n_clusters=k, linkage=method.split("_")[0],
                                       metric="cosine").fit_predict(x)
    raise ValueError(f"Unknown clustering method: {method}")


def measure(x, labels):
    sizes = np.unique(labels, return_counts=True)[1]
    if len(sizes) < 2 or len(sizes) >= len(x):
        raise ValueError("Silhouette requires between 2 and n-1 nonempty clusters.")
    return {
        "euclidean_silhouette": float(silhouette_score(x, labels)),
        "cosine_silhouette": float(silhouette_score(x, labels, metric="cosine")),
        "cluster_sizes": sorted(sizes.tolist()),
        "minimum_size_ok": bool(min(sizes) >= math.ceil(MIN_FRACTION * len(x))),
    }


def subset_stability(x, full_labels, method, k):
    values = []
    for seed in SEEDS:
        indices = np.sort(np.random.default_rng(seed).choice(
            len(x), size=int(0.8 * len(x)), replace=False))
        labels = partition(x[indices], method, k, seed)
        values.append(float(adjusted_rand_score(full_labels[indices], labels)))
    return {"ari_values": values, "mean_ari": float(np.mean(values)),
            "std_ari": float(np.std(values)), "min_ari": min(values)}


def benchmark(embeddings, historical_labels, methods=METHODS, ks=KS,
              baseline_name="historical_kmeans"):
    x = np.asarray(embeddings, dtype=float)
    historical_labels = np.asarray(historical_labels)
    if (x.ndim != 2 or len(x) != len(historical_labels) or not np.isfinite(x).all()
            or np.any(np.linalg.norm(x, axis=1) <= 0) or max(ks) >= int(0.8 * len(x))):
        raise ValueError("Invalid embedding array or cluster configuration.")
    # All alternatives are measured in the SAME original normalized embedding space.
    x = normalize(x)
    results = []
    partitions = {}
    for method in methods:
        for k in ks:
            labels = partition(x, method, k)
            row = {"method": method, "k": k, **measure(x, labels)}
            results.append(row)
            partitions[method, k] = labels
    eligible = [row for row in results if row["minimum_size_ok"]]
    if not eligible:
        raise ValueError("No clustering meets the predeclared minimum cluster size.")
    best = max(eligible, key=lambda r: (r["euclidean_silhouette"], -r["k"], r["method"]))
    # Measure robustness for the selected candidate and historical algorithm at its recorded K.
    historical_k = len(np.unique(historical_labels))
    baseline = {"method": baseline_name, "k": historical_k,
                **measure(x, historical_labels),
                "subset_stability": subset_stability(x, historical_labels, "kmeans", historical_k)}
    chosen = {**best, "subset_stability": subset_stability(
        x, partitions[best["method"], best["k"]], best["method"], best["k"])}
    return {
        "notice": "Exploratory same-corpus comparison; no ground-truth theme labels, no independent test corpus.",
        "versions": {"numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "n_papers": len(x), "embedding_dimensions": x.shape[1],
        "policy": {"methods": list(methods), "k_values": list(ks),
                   "minimum_cluster_fraction": MIN_FRACTION,
                   "selection": "Highest original-space Euclidean silhouette among eligible partitions; ties smaller K then method name.",
                   "stability": "ARI against the full partition restricted to the same 80% subset; refit from scratch.",
                   "subset_seeds": list(SEEDS)},
        "historical": baseline, "selected": chosen, "all_candidates": results,
    }


def run(root: Path = PROJECT_ROOT):
    verify_manifest(root)
    def read_csv(path):
        with (root / path).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    index = read_csv("outputs/embedding_index.csv")
    assignments = read_csv("outputs/cluster_assignments.csv")
    x = np.load(root / "outputs/embeddings.npy", allow_pickle=False)
    ids = [row["paper_id"] for row in index]
    if (len(set(ids)) != len(ids) or len(ids) != len(x)
            or [int(row["embedding_index"]) for row in index] != list(range(len(x)))
            or ids != [row["paper_id"] for row in assignments]):
        raise ValueError("Embedding index and recorded assignments do not align.")
    report = benchmark(x, [int(row["cluster"]) for row in assignments])
    report["input_hashes"] = {name: fingerprint(root / name) for name in (
        "outputs/embeddings.npy", "outputs/embedding_index.csv",
        "outputs/cluster_assignments.csv", "data/corpus.csv")}
    from .scope_review import HEALTH, XAI
    paper_by_id = {row["paper_id"]: row for row in read_csv("data/corpus.csv")}
    mask = np.array([bool(HEALTH.search(paper_by_id[pid]["title"])
                          and XAI.search(paper_by_id[pid]["title"] + " " + paper_by_id[pid]["abstract"]))
                     for pid in ids])
    scoped = normalize(x[mask].astype(float))
    if len(scoped) >= 15:
        scoped_labels = partition(scoped, "kmeans", 2)
        report["title_scope_sensitivity"] = {
            "notice": "Exploratory lexical subset, not validated relevance labels; scores on different corpora are not directly comparable.",
            "rule": "Healthcare term in title AND explanation-related term in title or abstract.",
            "papers": int(mask.sum()), "excluded": int((~mask).sum()),
            "comparison": benchmark(scoped, scoped_labels, baseline_name="scope_refit_kmeans"),
            "included_paper_ids": [pid for pid, keep in zip(ids, mask) if keep],
        }
    return report

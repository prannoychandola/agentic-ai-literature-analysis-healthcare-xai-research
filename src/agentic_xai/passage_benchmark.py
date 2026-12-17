"""Explore limitation/future-work passages, retaining exact source provenance."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import sklearn
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import normalize

from . import gap_analysis
from .config import PROJECT_ROOT
from .evidence_validation import verify_candidates
from .provenance import fingerprint, verify_manifest

METHODS = ("word_tfidf", "char_tfidf", "word_lsa")
KS = (2, 3, 4, 5, 6)
SEEDS = (11, 22, 33, 44, 55, 66, 77, 88, 99, 110)
MIN_FRACTION = 0.05


def passage_rows(candidates):
    """Collapse duplicate gap references, never collapse distinct source papers."""
    by_pair = {}
    for gap in candidates:
        for evidence in gap["supporting_evidence"]:
            key = evidence["paper_id"], evidence["evidence"]
            row = by_pair.setdefault(key, {"paper_id": key[0], "quote": key[1],
                                           "candidate_gap_ids": set()})
            row["candidate_gap_ids"].add(gap["gap_id"])
    rows = []
    for pair in sorted(by_pair):
        row = by_pair[pair]
        row["candidate_gap_ids"] = sorted(row["candidate_gap_ids"])
        row["passage_id"] = hashlib.sha256(json.dumps(pair, ensure_ascii=False,
                                                     separators=(",", ":")).encode("utf-8")).hexdigest()
        rows.append(row)
    return rows


def features(texts, method):
    if method == "char_tfidf":
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                               min_df=1, sublinear_tf=True).fit_transform(texts)
    if method not in ("word_tfidf", "word_lsa"):
        raise ValueError("Unknown passage representation.")
    x = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1,
                        sublinear_tf=True).fit_transform(texts)
    if method == "word_lsa":
        n = min(20, x.shape[0] - 1, x.shape[1] - 1)
        if n < 2:
            raise ValueError("Insufficient passage features for LSA.")
        return normalize(TruncatedSVD(n_components=n, random_state=42).fit_transform(x))
    return x


def cluster(texts, method, k, seed=42):
    matrix = features(texts, method)
    return KMeans(n_clusters=k, random_state=seed, n_init=20).fit_predict(matrix)


def score(reference_distances, labels):
    sizes = np.unique(labels, return_counts=True)[1]
    if len(sizes) < 2 or len(sizes) >= len(labels):
        return {"reference_cosine_silhouette": None, "cluster_sizes": sorted(sizes.tolist()),
                "eligible": False}
    return {"reference_cosine_silhouette": float(silhouette_score(
                reference_distances, labels, metric="precomputed")),
            "cluster_sizes": sorted(sizes.tolist()),
            "eligible": bool(min(sizes) >= math.ceil(MIN_FRACTION * len(labels)))}


def group_stability(rows, full_labels, method, k):
    papers = sorted({row["paper_id"] for row in rows})
    values = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        retained = set(rng.choice(papers, size=int(0.8 * len(papers)), replace=False))
        indices = [i for i, row in enumerate(rows) if row["paper_id"] in retained]
        if len(indices) <= k:
            raise ValueError("Insufficient passages in paper-group subsample.")
        labels = cluster([rows[i]["quote"] for i in indices], method, k, seed)
        values.append(float(adjusted_rand_score(full_labels[indices], labels)))
    return {"mean_ari": float(np.mean(values)), "min_ari": min(values), "ari_values": values}


def representative_terms(texts, labels):
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    matrix = vectorizer.fit_transform(texts)
    terms = vectorizer.get_feature_names_out()
    global_mean = np.asarray(matrix.mean(axis=0)).ravel()
    summary = []
    for label in sorted(set(labels)):
        mean = np.asarray(matrix[labels == label].mean(axis=0)).ravel()
        distinct = mean - global_mean
        order = np.argsort(-distinct, kind="stable")[:8]
        summary.append({"cluster": int(label), "passages": int(np.sum(labels == label)),
                        "descriptive_terms": [str(terms[i]) for i in order if distinct[i] > 0]})
    return summary


def benchmark(rows, parent_labels, methods=METHODS, ks=KS):
    from sklearn.metrics.pairwise import cosine_distances

    texts = [row["quote"] for row in rows]
    if len(rows) != len(parent_labels) or len({row["paper_id"] for row in rows}) < 10:
        raise ValueError("Require aligned passages and at least ten source papers.")
    # Shared, fixed lexical geometry for all partitions; lexical similarity is not clinical relevance.
    reference = (cosine_distances(features(texts, "word_tfidf")) +
                 cosine_distances(features(texts, "char_tfidf"))) / 2
    np.fill_diagonal(reference, 0.0)
    results, labels_by_key = [], {}
    for method in methods:
        for k in ks:
            labels = cluster(texts, method, k)
            row = {"method": method, "k": k, **score(reference, labels)}
            results.append(row)
            labels_by_key[method, k] = labels
    eligible = [r for r in results if r["eligible"]]
    if not eligible:
        raise ValueError("No eligible passage cluster configuration.")
    # Like-for-like K=2 comparison as well as exploratory selection over K.
    def selection(r):
        return r["reference_cosine_silhouette"], -r["k"], r["method"]
    best = max(eligible, key=selection)
    best_k2 = max((r for r in eligible if r["k"] == 2), key=selection)
    def annotate(candidate):
        labels = labels_by_key[candidate["method"], candidate["k"]]
        return {**candidate, "paper_group_stability": group_stability(
                    rows, labels, candidate["method"], candidate["k"]),
                "descriptive_clusters": representative_terms(texts, labels),
                "assignments": [{"passage_id": row["passage_id"], "cluster": int(label)}
                                for row, label in zip(rows, labels)]}
    return {
        "notice": "Exploratory lexical passage clustering; not independent theme labels or semantic validation.",
        "versions": {"numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "n_passages": len(rows), "n_source_papers": len({r["paper_id"] for r in rows}),
        "policy": {"reference": "Mean word and character TF-IDF cosine distance on these passages.",
                   "methods": list(methods), "k_values": list(ks), "minimum_cluster_fraction": MIN_FRACTION,
                   "selection": "Highest shared-reference silhouette; smaller K then method name breaks ties.",
                   "stability": "Refit representation and clustering on all passages from 80% sampled papers.",
                   "seeds": list(SEEDS)},
        "parent_paper_cluster_projection": {"k": len(set(parent_labels)), **score(reference, parent_labels)},
        "best_k2": annotate(best_k2), "selected": annotate(best), "all_candidates": results,
    }


def run(root: Path = PROJECT_ROOT):
    verify_manifest(root)
    corpus = gap_analysis.read_csv(root / "data/corpus.csv")
    candidates_path = root / "outputs/gap_analysis.json"
    candidates = json.loads(candidates_path.read_text(encoding="utf-8"))["candidate_gaps"]
    verified = verify_candidates(corpus, candidates, gap_analysis.GAP_DEFINITIONS,
                                 gap_analysis.deduplicate_evidence(gap_analysis.extract_evidence(corpus)))
    rows = passage_rows(candidates)
    with (root / "outputs/cluster_assignments.csv").open(encoding="utf-8", newline="") as handle:
        original = {r["paper_id"]: int(r["cluster"]) for r in csv.DictReader(handle)}
    report = benchmark(rows, [original[row["paper_id"]] for row in rows])
    report["verified_reference_count"] = verified["verified_evidence_references"]
    report["input_hashes"] = {name: fingerprint(root / name) for name in (
        "data/corpus.csv", "outputs/gap_analysis.json", "outputs/cluster_assignments.csv")}
    # Map immutable IDs to verified source and quote digests; don't duplicate every quote.
    report["passage_index"] = [{"passage_id": row["passage_id"], "paper_id": row["paper_id"],
                               "quote_sha256": hashlib.sha256(row["quote"].encode("utf-8")).hexdigest(),
                               "candidate_gap_ids": row["candidate_gap_ids"]} for row in rows]
    return report

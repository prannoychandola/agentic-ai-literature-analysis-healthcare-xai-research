import unittest
import numpy as np
from agentic_xai.cluster_benchmark import benchmark, measure
from agentic_xai.scope_review import review_queue


class QualityAuditTests(unittest.TestCase):
    def test_separation_and_stability_on_known_clusters(self):
        rng = np.random.default_rng(5)
        x = np.concatenate([rng.normal([1, 0, 0], 0.03, (20, 3)),
                            rng.normal([0, 1, 0], 0.03, (20, 3))])
        labels = np.repeat([0, 1], 20)
        result = benchmark(x, labels, methods=("kmeans", "average_cosine"), ks=(2, 3))
        self.assertEqual(len(result["all_candidates"]), 4)
        self.assertEqual(result["selected"]["k"], 2)
        self.assertGreater(result["selected"]["euclidean_silhouette"], 0.8)
        self.assertGreater(result["selected"]["subset_stability"]["mean_ari"], 0.9)
        self.assertFalse(measure(x, np.r_[np.zeros(39), 1])["minimum_size_ok"])

    def test_scope_queue_not_gold_labels(self):
        papers = [{"paper_id": "p1", "title": "XAI in sport", "abstract": "Coaches use explanations."},
                  {"paper_id": "p2", "title": "XAI in healthcare", "abstract": "Medical care."}]
        gaps = [{"gap_id": "G", "gap_statement": "Potential gap", "supporting_evidence": [
            {"paper_id": "p2", "evidence": "Medical care."},
            {"paper_id": "p1", "evidence": "Coaches use explanations."}]}]
        rows, counts = review_queue(papers, gaps)
        self.assertEqual(counts["scope_review_references"], 1)
        self.assertEqual(rows[0]["paper_id"], "p1")
        self.assertTrue(all(not row["reviewer_support_decision"] for row in rows))
        self.assertEqual(counts["reviewed_references"], 0)

    def test_checked_in_benchmark_references_current_inputs(self):
        import json
        from agentic_xai.config import PROJECT_ROOT
        from agentic_xai.provenance import fingerprint
        from agentic_xai.cluster_benchmark import METHODS, KS
        report = json.loads((PROJECT_ROOT / "benchmarks/clustering-quality.json").read_text(encoding="utf-8"))
        for name, expected in report["input_hashes"].items():
            self.assertEqual(fingerprint(PROJECT_ROOT / name), expected)
        for result in (report, report["title_scope_sensitivity"]["comparison"]):
            self.assertEqual(len(result["all_candidates"]), len(METHODS) * len(KS))
            best = max((row for row in result["all_candidates"] if row["minimum_size_ok"]),
                       key=lambda row: (row["euclidean_silhouette"], -row["k"], row["method"]))
            self.assertEqual(result["selected"]["method"], best["method"])
            self.assertEqual(result["selected"]["k"], best["k"])
        self.assertEqual(report["scope_review"]["reviewed_references"], 0)

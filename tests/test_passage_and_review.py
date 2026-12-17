import json
import unittest

from agentic_xai.config import PROJECT_ROOT
from agentic_xai.passage_benchmark import passage_rows, METHODS, KS
from agentic_xai.provenance import fingerprint
from agentic_xai.review_consensus import compare_reviews
from agentic_xai.scope_review import review_queue


class PassageReviewTests(unittest.TestCase):
    def setUp(self):
        self.corpus = [{"paper_id": "A", "title": "XAI in healthcare", "abstract": "Validation needed."},
                       {"paper_id": "B", "title": "XAI in sport", "abstract": "Validation needed."}]
        self.gaps = [{"gap_id": "G1", "gap_statement": "Gap 1", "supporting_evidence": [
            {"paper_id": "A", "evidence": "Validation needed."}]},
            {"gap_id": "G2", "gap_statement": "Gap 2", "supporting_evidence": [
                {"paper_id": "A", "evidence": "Validation needed."},
                {"paper_id": "B", "evidence": "Validation needed."}]}]

    def test_dedup_retains_sources_and_multitheme(self):
        rows = passage_rows(self.gaps)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["candidate_gap_ids"], ["G1", "G2"])
        self.assertNotEqual(rows[0]["passage_id"], rows[1]["passage_id"])

    def test_blank_review_does_not_become_support(self):
        rows, _ = review_queue(self.corpus, self.gaps)
        report = compare_reviews(rows, rows, rows, "one", "two")
        self.assertEqual(report["status_counts"], {"pending": 3})
        self.assertIsNone(report["per_dimension"]["reviewer_domain_decision"]["cohen_kappa"])

    def test_agreement_and_disagreement_are_distinct(self):
        rows, _ = review_queue(self.corpus, self.gaps)
        a = [dict(row, reviewer_domain_decision="relevant", reviewer_support_decision="direct") for row in rows]
        b = [dict(row) for row in a]
        b[0]["reviewer_support_decision"] = "unsupported"
        report = compare_reviews(rows, a, b, "A", "B")
        self.assertEqual(report["status_counts"]["agreed_relevant_direct"], 2)
        self.assertEqual(report["status_counts"]["disagreement"], 1)
        self.assertAlmostEqual(report["per_dimension"]["reviewer_support_decision"]["agreement"], 2/3)
        with self.assertRaises(ValueError):
            compare_reviews(rows, a, a, "A", "a")
        with self.assertRaises(ValueError):
            compare_reviews(rows, a, b[:-1], "A", "B")
        b[0]["title"] = "tampered"
        with self.assertRaises(ValueError):
            compare_reviews(rows, a, b, "A", "B")

    def test_checked_in_passage_report_integrity(self):
        report = json.loads((PROJECT_ROOT / "benchmarks/passage-clustering.json").read_text(encoding="utf-8"))
        for path, expected in report["input_hashes"].items():
            self.assertEqual(fingerprint(PROJECT_ROOT / path), expected)
        self.assertEqual(len(report["all_candidates"]), len(METHODS) * len(KS))
        self.assertEqual(len(report["selected"]["assignments"]), report["n_passages"])
        self.assertEqual(len({row["passage_id"] for row in report["passage_index"]}), report["n_passages"])

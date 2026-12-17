import copy
import json
import unittest

from agentic_xai import gap_analysis
from agentic_xai.evidence_validation import verify_candidates


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = gap_analysis.load_corpus()
        cls.candidates = json.loads(gap_analysis.RESULTS_PATH.read_text(encoding="utf-8"))["candidate_gaps"]
        cls.extracted = gap_analysis.deduplicate_evidence(gap_analysis.extract_evidence(cls.corpus))

    def check(self, candidates):
        return verify_candidates(self.corpus, candidates, gap_analysis.GAP_DEFINITIONS, self.extracted)

    def test_real_checked_in_artifact_has_traceable_evidence(self):
        report = self.check(self.candidates)
        self.assertEqual(report["candidate_count"],4)
        self.assertEqual(report["verified_evidence_references"],96)
        self.assertTrue(all(span["end"] > span["start"] for span in report["spans"]))

    def test_fabricated_quote_and_wrong_rule_are_rejected(self):
        fabricated = copy.deepcopy(self.candidates)
        fabricated[0]["supporting_evidence"][0]["evidence"] = "not a real abstract sentence"
        with self.assertRaisesRegex(ValueError,"does not occur"):
            self.check(fabricated)
        changed = copy.deepcopy(self.candidates)
        changed[0]["supporting_evidence"][0]["evidence_type"] = "invalid category"
        with self.assertRaisesRegex(ValueError,"fails declared"):
            self.check(changed)

    def test_changed_claim_and_inconsistent_count_fail(self):
        changed = copy.deepcopy(self.candidates)
        changed[0]["gap_statement"] = "unsupported invented claim"
        with self.assertRaisesRegex(ValueError,"does not match"):
            self.check(changed)
        changed = copy.deepcopy(self.candidates)
        changed[0]["evidence_count"] += 1
        with self.assertRaisesRegex(ValueError,"invalid evidence metadata"):
            self.check(changed)

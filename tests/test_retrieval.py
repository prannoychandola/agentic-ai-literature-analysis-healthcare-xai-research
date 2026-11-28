"""Focused offline checks for literature screening and retrieval behavior."""

import unittest
from unittest.mock import Mock, patch

from agentic_xai.retrieval import RateLimiter, deduplicate_records, request_with_retry


class DeduplicationTests(unittest.TestCase):
    def test_merges_transitive_matches_and_keeps_most_complete_record(self) -> None:
        records = [
            {"source": "arxiv", "paper_id": "a", "doi": "10.1/one", "title": "First", "abstract": ""},
            {"source": "arxiv", "paper_id": "b", "doi": "10.1/two", "title": "Bridge", "abstract": "short"},
            {"source": "semantic_scholar", "paper_id": "c", "doi": "https://doi.org/10.1/one", "title": "Bridge", "abstract": "a much longer reviewed abstract"},
        ]
        selected, removed = deduplicate_records(records)
        self.assertEqual(removed, 2)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["paper_id"], "c")

    def test_keeps_records_without_identity_fields_separate(self) -> None:
        selected, removed = deduplicate_records([{"title": ""}, {"title": ""}])
        self.assertEqual((len(selected), removed), (2, 0))


class RequestRetryTests(unittest.TestCase):
    def test_returns_success_after_retryable_response(self) -> None:
        session = Mock()
        session.get.side_effect = [
            Mock(status_code=503, headers={}),
            Mock(status_code=200, headers={}),
        ]
        failures = {}
        with patch("agentic_xai.retrieval.time.sleep"):
            response = request_with_retry(session, "https://example.test", {}, {}, RateLimiter(0), "test", failures)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(session.get.call_count, 2)
        self.assertEqual(failures, {})

    def test_does_not_retry_authorization_failure(self) -> None:
        session = Mock()
        session.get.return_value = Mock(status_code=403, headers={})
        failures = {}
        response = request_with_retry(session, "https://example.test", {}, {}, RateLimiter(0), "test", failures)
        self.assertIsNone(response)
        self.assertEqual(session.get.call_count, 1)
        self.assertEqual(failures["test"]["http_status"], 403)


if __name__ == "__main__":
    unittest.main()
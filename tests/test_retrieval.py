"""Focused offline checks for literature screening and retrieval behavior."""

import unittest
from unittest.mock import Mock, patch

from agentic_xai import retrieval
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


class SourceFailureTests(unittest.TestCase):
    @patch.object(retrieval, "save_progress")
    def test_invalid_payload_does_not_enter_corpus(self, progress):
        session = Mock()
        session.get.return_value = Mock(status_code=200, json=Mock(return_value=[]))
        raw, status = [], {}
        retrieval.retrieve_semantic_scholar(session, raw, status, "start", "test-key")
        self.assertEqual(raw, [])
        self.assertEqual(status["semantic_scholar"]["status"], "failed")

    @patch.object(retrieval, "save_progress")
    def test_authorization_failure_does_not_try_fallback(self, progress):
        session = Mock()
        session.get.return_value = Mock(status_code=403)
        raw, status = [], {}
        retrieval.retrieve_semantic_scholar(session, raw, status, "start", "test-key")
        self.assertEqual(session.get.call_count, 1)
        self.assertEqual(status["semantic_scholar"]["status"], "failed")

    @patch.object(retrieval, "save_progress")
    @patch.object(retrieval, "write_csv")
    @patch.object(retrieval, "retrieve_arxiv")
    @patch.object(retrieval, "retrieve_semantic_scholar")
    @patch.object(retrieval, "get_semantic_scholar_api_key", return_value="test-key")
    @patch.object(retrieval, "get_arxiv_contact_email", return_value="test@example.test")
    def test_incomplete_run_preserves_corpus(self, email, key, scholar, arxiv, write, progress):
        self.assertEqual(retrieval.run(overwrite=True), 1)
        write.assert_not_called()
        progress.assert_called_once()


if __name__ == "__main__":
    unittest.main()
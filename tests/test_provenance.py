import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agentic_xai import clustering
from agentic_xai.provenance import FILES, MANIFEST, verify_manifest, write_manifest


class AnalysisProvenanceTests(unittest.TestCase):
    def test_checked_in_artifact_fingerprints_match(self):
        verify_manifest()

    def test_mixed_artifacts_are_rejected_and_text_checkouts_are_portable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in FILES:
                file = root / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(b"test\n")
            write_manifest(root)
            verify_manifest(root)
            (root / "data/corpus.csv").write_bytes(b"test\r\n")
            verify_manifest(root)
            (root / "data/corpus.csv").write_bytes(b"changed\n")
            with self.assertRaisesRegex(RuntimeError, "Stale or modified"):
                verify_manifest(root)
            (root / MANIFEST).unlink()
            with self.assertRaisesRegex(RuntimeError, "manifest"):
                verify_manifest(root)

    def test_failed_clustering_does_not_replace_saved_embeddings(self):
        with patch.object(clustering, "load_corpus", return_value=[]), \
             patch.object(clustering, "prepare_embedding_rows", return_value=([], ["sample"])), \
             patch.object(clustering, "set_reproducible_seeds"), \
             patch.object(clustering, "load_embedding_model"), \
             patch.object(clustering, "create_embeddings"), \
             patch.object(clustering, "evaluate_clusters", side_effect=RuntimeError("invalid matrix")), \
             patch.object(clustering, "save_embeddings") as save:
            with self.assertRaisesRegex(RuntimeError, "invalid matrix"):
                clustering.run(overwrite=True)
            save.assert_not_called()

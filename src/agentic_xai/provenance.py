"""Fingerprint corpus/analysis artifacts to detect mixed or stale study state."""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

from .config import PROJECT_ROOT

FILES = (
    "data/corpus.csv",
    "outputs/embeddings.npy",
    "outputs/embedding_index.csv",
    "outputs/cluster_assignments.csv",
    "outputs/clustering_results.json",
)
MANIFEST = "outputs/analysis_manifest.json"


def fingerprint(path: Path) -> str:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise RuntimeError(f"Missing analysis input: {path.name}") from exc
    # Git text checkouts can use CRLF on Windows; fingerprint canonical LF.
    if path.suffix in {".csv", ".json"}:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def build_manifest(root: Path = PROJECT_ROOT) -> dict:
    return {"schema_version": 1, "algorithm": "sha256 (LF-normalized text)",
            "files": {name: fingerprint(root / name) for name in FILES}}


def write_manifest(root: Path = PROJECT_ROOT) -> None:
    payload = build_manifest(root)
    path = root / MANIFEST
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def verify_manifest(root: Path = PROJECT_ROOT) -> None:
    try:
        stored = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("Analysis manifest is missing or invalid; regenerate clustering first.") from exc
    actual = build_manifest(root)
    if not isinstance(stored, dict) or stored.get("schema_version") != 1 or stored.get("algorithm") != actual["algorithm"]:
        raise RuntimeError("Unsupported analysis manifest format.")
    files = stored.get("files")
    if not isinstance(files, dict) or set(files) != set(FILES):
        raise RuntimeError("Analysis manifest has an incomplete artifact list.")
    mismatched = [name for name in FILES if files[name] != actual["files"][name]]
    if mismatched:
        raise RuntimeError("Stale or modified analysis artifacts: " + ", ".join(mismatched) +
                           ". Regenerate clustering before downstream analysis.")

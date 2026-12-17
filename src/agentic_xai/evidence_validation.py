"""Validate evidence identity, source spans and rule consistency before publication."""
from __future__ import annotations

import hashlib
import re
from typing import Any


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def verify_candidates(corpus: list[dict], candidates: list[dict], definitions: dict,
                      extracted: list[dict]) -> dict[str, Any]:
    papers = {}
    for row in corpus:
        paper_id = row.get("paper_id", "").strip()
        if not paper_id or paper_id in papers:
            raise ValueError("Corpus paper IDs must be nonempty and unique.")
        papers[paper_id] = row
    allowed = {(item["paper_id"], item["theme"], item["evidence"], item["evidence_type"])
               for item in extracted}
    gap_ids = set()
    spans = []
    for candidate in candidates:
        gap = candidate.get("gap_id")
        if gap not in definitions or gap in gap_ids:
            raise ValueError("Unknown or duplicate gap ID.")
        gap_ids.add(gap)
        definition = definitions[gap]
        if candidate.get("gap_statement") != definition["gap_statement"] or candidate.get("gap_type") != definition["gap_type"]:
            raise ValueError(f"{gap}: gap statement does not match its declared rule.")
        ids, titles = candidate["supporting_paper_ids"], candidate["supporting_titles"]
        evidence = candidate["supporting_evidence"]
        if len(ids) != len(set(ids)) or len(ids) != len(titles) or candidate["evidence_count"] != len(evidence):
            raise ValueError(f"{gap}: invalid evidence metadata.")
        if set(ids) != {item["paper_id"] for item in evidence}:
            raise ValueError(f"{gap}: source list does not match evidence references.")
        if len(ids) < 3 and len(evidence) < 2:
            raise ValueError(f"{gap}: minimum evidence policy not met.")
        for paper_id, title in zip(ids, titles):
            if paper_id not in papers or title != papers[paper_id].get("title", "").strip():
                raise ValueError(f"{gap}: unknown paper ID or mismatched title.")
        seen = set()
        for item in evidence:
            paper_id = item["paper_id"]
            quote = item["evidence"]
            key = (paper_id, quote)
            if key in seen:
                raise ValueError(f"{gap}: duplicate evidence.")
            seen.add(key)
            if item.get("is_direct_quote") is not True:
                raise ValueError(f"{gap}: expected a direct abstract quote.")
            abstract = normalize(papers[paper_id].get("abstract", ""))
            start = abstract.find(quote) if isinstance(quote, str) and quote else -1
            if start < 0:
                raise ValueError(f"{gap}: quote does not occur in source abstract.")
            if (paper_id, definition["theme"], quote, item["evidence_type"]) not in allowed:
                raise ValueError(f"{gap}: quote fails declared theme/limitation rules.")
            spans.append({"gap_id":gap, "paper_id":paper_id, "start":start, "end":start+len(quote),
                          "quote_sha256":hashlib.sha256(quote.encode("utf-8")).hexdigest()})
    return {"candidate_count":len(candidates), "verified_evidence_references":len(spans),
            "unique_papers":len({span["paper_id"] for span in spans}), "spans":spans,
            "coordinate_system":"Python character offsets in whitespace-normalized abstracts, end exclusive; first exact occurrence",
            "notice":"Source identity and declared rule consistency only; not semantic entailment or expert validation."}

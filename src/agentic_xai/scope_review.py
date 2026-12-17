"""Generate a transparent evidence-review queue, not automated gold labels."""
from __future__ import annotations

import re
from collections import Counter

HEALTH = re.compile(
    r"\b(?:health\w*|clinic\w*|medic\w*|patient\w*|hospital\w*|"
    r"diagnos\w*|disease\w*|cancer\w*|tumou?r\w*|radiolog\w*|"
    r"cardio\w*|surg\w*|nurs\w*|biomed\w*|therap\w*|mental health)\b", re.I)
XAI = re.compile(
    r"\b(?:xai|explainab\w*|interpretabil\w*|interpretable|explanation\w*|"
    r"shap|lime|counterfactual\w*|saliency|feature attribution)\b", re.I)


def scope_signals(text, pattern):
    return sorted({match.group().lower() for match in pattern.finditer(text)})


def review_queue(corpus, candidates):
    """Flag missing title/abstract signals; do not mark papers as expert-approved."""
    papers = {p["paper_id"]: p for p in corpus}
    rows = []
    for gap in candidates:
        for evidence in gap["supporting_evidence"]:
            paper = papers[evidence["paper_id"]]
            title = paper["title"]
            document = title + " " + paper.get("abstract", "")
            health, xai = scope_signals(document, HEALTH), scope_signals(document, XAI)
            title_health = scope_signals(title, HEALTH)
            has_both = bool(health and xai)
            reasons = []
            if not has_both:
                reasons.append("missing_domain_or_xai_document_signal")
            if not title_health:
                reasons.append("no_healthcare_signal_in_title")
            # Even a both-signal document may be a multi-domain paper or an irrelevant quote.
            rows.append({
                "gap_id": gap["gap_id"], "paper_id": paper["paper_id"], "title": title,
                "gap_statement": gap["gap_statement"], "evidence_quote": evidence["evidence"],
                "health_signals": ";".join(health), "xai_signals": ";".join(xai),
                "title_health_signals": ";".join(title_health),
                "flag_reasons": ";".join(reasons),
                "priority": "scope_review" if reasons else "routine_review",
                "reviewer_domain_decision": "", "reviewer_support_decision": "",
                "reviewer_notes": "",
            })
    rows.sort(key=lambda row: (row["priority"] != "scope_review", row["gap_id"], row["paper_id"],
                               row["evidence_quote"]))
    counts = Counter(row["priority"] for row in rows)
    return rows, {"references": len(rows), "scope_review_references": counts["scope_review"],
                  "scope_review_papers": len({row["paper_id"] for row in rows if row["priority"] == "scope_review"}),
                  "routine_review_references": counts["routine_review"],
                  "reviewed_references": 0,
                  "notice": "Keyword signals prioritize manual domain/entailment review; they do not establish relevance or novelty."}

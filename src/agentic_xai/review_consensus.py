"""Validate two independent human review exports; never infer missing decisions."""
from __future__ import annotations

from collections import Counter

from sklearn.metrics import cohen_kappa_score

DIMENSIONS = {
    "reviewer_domain_decision": {"relevant", "irrelevant", "uncertain"},
    "reviewer_support_decision": {"direct", "partial", "unsupported", "uncertain"},
}
MUTABLE = set(DIMENSIONS) | {"reviewer_notes"}


def key(row):
    return row["gap_id"], row["paper_id"], row["evidence_quote"]


def validate(expected, supplied):
    canonical = {key(row): row for row in expected}
    received = {}
    for row in supplied:
        try:
            row_key = key(row)
        except KeyError as exc:
            raise ValueError("Review row is missing immutable identity fields.") from exc
        if row_key in received or row_key not in canonical:
            raise ValueError("Unknown, altered, or duplicate evidence identity.")
        source = canonical[row_key]
        if any(row.get(field) != value for field, value in source.items() if field not in MUTABLE):
            raise ValueError("Immutable evidence metadata changed.")
        decisions = {}
        for field, allowed in DIMENSIONS.items():
            if field not in row:
                raise ValueError(f"Missing decision column: {field}")
            if not isinstance(row[field], str):
                raise ValueError(f"Missing or malformed decision value: {field}")
            label = row[field].strip().lower()
            if label and label not in allowed:
                raise ValueError(f"Invalid decision in {field}: {label}")
            decisions[field] = label
        received[row_key] = {**decisions, "reviewer_notes": row.get("reviewer_notes", "")}
    if set(received) != set(canonical):
        raise ValueError("Review file must contain the entire canonical queue; leave unfinished decisions blank.")
    return received


def compare_reviews(expected, reviewer_a_rows, reviewer_b_rows, reviewer_a, reviewer_b):
    if not reviewer_a.strip() or not reviewer_b.strip() or reviewer_a.strip().casefold() == reviewer_b.strip().casefold():
        raise ValueError("Provide distinct nonempty reviewer identities.")
    a, b = validate(expected, reviewer_a_rows), validate(expected, reviewer_b_rows)
    dimensions = {}
    for field in DIMENSIONS:
        pairs = [(a[k][field], b[k][field]) for k in a if a[k][field] and b[k][field]]
        observed = sum(left == right for left, right in pairs)
        # Kappa is undefined if both reviewers only supplied the same single category.
        labels = {label for pair in pairs for label in pair}
        kappa = float(cohen_kappa_score(*zip(*pairs))) if pairs and len(labels) > 1 else None
        dimensions[field] = {"paired_decisions": len(pairs),
                             "agreement": observed / len(pairs) if pairs else None,
                             "cohen_kappa": kappa}
    status_counts, rows = Counter(), []
    for original in expected:
        k = key(original)
        left, right = a[k], b[k]
        if not all(left[field] and right[field] for field in DIMENSIONS):
            status = "pending"
        elif any(left[field] != right[field] for field in DIMENSIONS):
            status = "disagreement"
        elif any(left[field] == "uncertain" for field in DIMENSIONS):
            status = "agreed_uncertain"
        elif (left["reviewer_domain_decision"] == "relevant"
              and left["reviewer_support_decision"] == "direct"):
            status = "agreed_relevant_direct"
        else:
            status = "agreed_other"
        status_counts[status] += 1
        rows.append({**{field: original[field] for field in ("gap_id", "paper_id", "title", "evidence_quote")},
                     "reviewer_a": left, "reviewer_b": right, "status": status})
    return {"notice": "Human review agreement, not proof of novelty; blank decisions remain unreviewed.",
            "reviewers": [reviewer_a.strip(), reviewer_b.strip()], "references": len(expected),
            "per_dimension": dimensions, "status_counts": dict(status_counts), "rows": rows}

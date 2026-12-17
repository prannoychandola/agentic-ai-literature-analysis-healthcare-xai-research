"""Compare two completed or partial independent review queues."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_xai import gap_analysis
from agentic_xai.evidence_validation import verify_candidates
from agentic_xai.provenance import verify_manifest
from agentic_xai.review_consensus import compare_reviews
from agentic_xai.scope_review import review_queue


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-a", type=Path, required=True)
    parser.add_argument("--review-b", type=Path, required=True)
    parser.add_argument("--reviewer-a", required=True)
    parser.add_argument("--reviewer-b", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.review_a.resolve() == args.review_b.resolve():
        parser.error("Use distinct review files.")
    verify_manifest()
    corpus = gap_analysis.load_corpus()
    candidates = json.loads(gap_analysis.RESULTS_PATH.read_text(encoding="utf-8"))["candidate_gaps"]
    verify_candidates(corpus, candidates, gap_analysis.GAP_DEFINITIONS,
                      gap_analysis.deduplicate_evidence(gap_analysis.extract_evidence(corpus)))
    expected, _ = review_queue(corpus, candidates)
    report = compare_reviews(expected, read(args.review_a), read(args.review_b),
                             args.reviewer_a, args.reviewer_b)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()

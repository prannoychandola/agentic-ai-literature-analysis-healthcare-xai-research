"""Reproduce an offline clustering benchmark and prepare a manual scope review."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_xai import gap_analysis
from agentic_xai.cluster_benchmark import run
from agentic_xai.evidence_validation import verify_candidates
from agentic_xai.scope_review import review_queue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if (args.output_dir / "evidence-review.csv").exists() or (args.output_dir / "clustering-quality.json").exists():
        parser.error("Choose a new output directory to preserve existing reviews and reports.")
    report = run()
    corpus = gap_analysis.load_corpus()
    candidates = json.loads(gap_analysis.RESULTS_PATH.read_text(encoding="utf-8"))["candidate_gaps"]
    verify_candidates(corpus, candidates, gap_analysis.GAP_DEFINITIONS,
                      gap_analysis.deduplicate_evidence(gap_analysis.extract_evidence(corpus)))
    rows, report["scope_review"] = review_queue(corpus, candidates)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "clustering-quality.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    # Always use a new queue path: never overwrite a reviewer's work.
    queue = args.output_dir / "evidence-review.csv"
    with queue.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"historical": report["historical"], "selected": report["selected"],
                      "scope_review": report["scope_review"]}, indent=2))


if __name__ == "__main__":
    main()

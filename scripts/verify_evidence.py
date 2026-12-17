"""Read and verify existing gap artifacts without regenerating research results."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_xai import gap_analysis
from agentic_xai.evidence_validation import verify_candidates
from agentic_xai.provenance import verify_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    verify_manifest()
    corpus = gap_analysis.load_corpus()
    candidates = json.loads(gap_analysis.RESULTS_PATH.read_text(encoding="utf-8"))["candidate_gaps"]
    result = verify_candidates(corpus, candidates, gap_analysis.GAP_DEFINITIONS,
                               gap_analysis.deduplicate_evidence(gap_analysis.extract_evidence(corpus)))
    rendered = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()

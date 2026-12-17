"""Run local clustering-stability evaluation from any working directory."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_xai.stability import run


if __name__ == "__main__":
    try:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--overwrite', action='store_true', help='replace existing stability outputs')
        raise SystemExit(run(overwrite=parser.parse_args().overwrite))
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

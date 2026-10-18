"""Verify a saved common matcher component without loading a model."""

import argparse
import json
from pathlib import Path

from pferi.matcher import load_common_matcher_pair


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", nargs="?", type=Path,
        default=root / "local_data/history/outputs/m3/common_matcher_runs/run_component_check",
    )
    args = parser.parse_args()
    result = load_common_matcher_pair(args.folder)
    print(json.dumps({key: result[key] for key in (
        "status", "score", "identity_verification", "scientific_status",
    )}, indent=2))


if __name__ == "__main__":
    main()

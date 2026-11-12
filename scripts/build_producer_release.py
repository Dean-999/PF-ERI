"""Build the reproducible producer release from audit evidence and JUnit XML."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
# The bundled CLI must execute its shipped source tree, not an older installed package.
if not (SOURCE_ROOT / "pferi" / "producer_release.py").is_file():
    raise RuntimeError("producer release CLI requires the sibling src/pferi source package")
sys.path.insert(0, str(SOURCE_ROOT))

from pferi.producer_release import build_producer_release  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--junit", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = build_producer_release(
        args.output,
        baseline_path=args.baseline,
        evidence_path=args.evidence,
        junit_path=args.junit,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

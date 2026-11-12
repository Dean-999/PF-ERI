"""Import registered supplemental files or acquire and inventory external sources."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pferi.data.legacy import copy_registered_resources


def main(argv: list[str] | None = None) -> int:
    repository_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registry", type=Path, default=repository_root / "sources" / "migration.json",
        help="migration registry (default: sources/migration.json)",
    )
    parser.add_argument("--source-id", help="supplemental source registry ID or one external source ID")
    parser.add_argument("--external", action="store_true", help="inventory the configured external sources")
    parser.add_argument("--fetch-eidc", action="store_true", help="download the public EIDC release with --external")
    parser.add_argument("--config", type=Path, default=repository_root / "configs" / "resources.yaml")
    parser.add_argument("--output", type=Path, help="external intake report (default: outputs/m2/external_sources/report.json)")
    args = parser.parse_args(argv)
    if args.external:
        from pferi.data.external import run_external_intake

        output = args.output or repository_root / "outputs" / "m2" / "external_sources" / "report.json"
        report = run_external_intake(
            args.config, output,
            fetch=args.fetch_eidc, source_id=args.source_id,
        )
        print(json.dumps({
            "schema_version": report["schema_version"], "report_path": str(output),
            "sources": {key: {
                **{field: item["inventory"][field] for field in (
                    "status", "file_count", "scientific_admission",
                )},
                "source_annotation_status": (item["inventory"].get("source_annotations") or {}).get("admission", "NOT_AVAILABLE"),
            } for key, item in report["sources"].items()},
        }, indent=2, sort_keys=True))
        return 0
    if args.fetch_eidc or args.output or args.config != repository_root / "configs" / "resources.yaml":
        parser.error("--fetch-eidc, --config and --output require --external")
    if not args.source_id:
        parser.error("--source-id is required unless --external is selected")
    print(json.dumps(copy_registered_resources(args.registry, args.source_id), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

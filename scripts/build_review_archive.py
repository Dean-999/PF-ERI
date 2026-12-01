"""Build the anonymous code-and-data material shared with reviewers for double-anonymous peer review.

The archive carries the analysis and figure code, the saved derived inputs (pair scores, side predictions, human
side labels and frozen embeddings) and every saved result the manuscript reports. Absolute local paths in copied
JSON records are rewritten relative to the repository; the build fails if any identifying string remains.
No photographs, model weights or provider metadata are included.
"""

from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

DEFAULT_OUTPUT = ROOT / "outputs/submission/review_repository"
PROVIDER = ROOT / "local_data/czechlynx/czechlynx_real.csv"
LABELS = "local_data/annotations/image_attributes/private/collected/labels.json"

# Repository-relative files and glob patterns copied into the archive.
MEMBERS = (
    "pyproject.toml", "uv.lock", "src/pferi/**/*.py",
    "scripts/flank_shortcut.py", "scripts/plot_flank_shortcut.py", "scripts/second_matcher.py",
    "scripts/leopard_replication.py", "scripts/q8_bonus.py", "scripts/q3_gate.py", "scripts/q5_development.py",
    "scripts/estimate_sides.py", "scripts/score_pairs.py",
    LABELS,
    "outputs/m2/pair_scoring/plan.json", "outputs/m2/pair_scoring/scores.json",
    "outputs/m2/pair_scoring/features/features_*.npz",
    "outputs/m2/side_estimator/predictions.json", "outputs/m2/side_estimator/fit_out_of_fold.json",
    "outputs/m2/side_estimator/report.json",
    "outputs/m2/risk_preparation/targets/targets.json", "outputs/m2/risk_preparation/catalog/catalog.json",
    "outputs/m2/second_matcher/report.json", "outputs/m2/second_matcher/features/shard_*.npz",
    "outputs/m2/leopard_replication/plan.json", "outputs/m2/leopard_replication/features.npz",
    "outputs/m2/leopard_replication/report.json", "outputs/m2/leopard_replication/control_report.json",
    "outputs/m2/flank_shortcut/*.json", "outputs/m2/flank_shortcut/erasure_replicates.npz",
    "outputs/m2/flank_shortcut/holdout_erasure.started",
    "outputs/m2/q4/report.json", "outputs/m2/q6/decomposition.json", "outputs/m2/q8/*.json",
)

# Frozen embeddings (about 290 MB); --without-embeddings leaves them out to keep the shared material small.
EMBEDDINGS = (
    "outputs/m2/pair_scoring/features/features_*.npz", "outputs/m2/second_matcher/features/shard_*.npz",
    "outputs/m2/leopard_replication/features.npz",
)

WITHOUT_EMBEDDINGS_NOTE = """\
This review copy omits the frozen MiewID, DINOv2-S and MegaDescriptor embeddings (about 290 MB); they will
be archived with the code on acceptance. Without them, the
cancellation law (--law), the flank-aware thresholds (--threshold-bound) and the skeleton-side decomposition
(--pose-decomposition) rerun from this archive. Every other analysis is provided as its saved result.

"""

# Research-plan sections, frozen before computation, that define the reported analyses.
PROTOCOL_SECTIONS = (
    "## Flank shortcut", "## Identity-by-flank decomposition", "## Second re-identification matcher",
    "## Where the bonus lives", "## Side axis across species", "## Erasure as a training-free correction",
    "## Erasure: held-out check", "## Strong linear side probe", "## Cross-flank retrieval",
    "## Two formal results on the bonus", "## Catalogue replay", "## Q8: removing the flank bonus",
)

FORBIDDEN = re.compile(r"dshen|darlington|dean\s*shen|/Users/|/home/", re.IGNORECASE)
TEXT_SUFFIXES = {".py", ".json", ".toml", ".lock", ".txt", ".started"}

REPRODUCE = """\
Code and data for peer review

This archive holds the analysis code, the saved derived inputs and every saved result reported in the
manuscript. Its scripts rerun the reported analyses from frozen embeddings and pair scores, with the
exceptions listed at the end. Model inference and the Q8 adapter training are not rerun here; their scripts
are included for inspection.

Contents
  src/pferi/                  analysis library
  scripts/                    entry points (see below)
  outputs/m2/pair_scoring/    pair plan, MiewID pair scores and frozen MiewID and DINOv2-S embeddings
  outputs/m2/side_estimator/  side predictions (FIT out-of-fold, TUNE adopted)
  outputs/m2/second_matcher/  frozen MegaDescriptor embeddings and report
  outputs/m2/leopard_replication/  Leopard ID 2022 pair plan, MiewID embeddings and reports
  outputs/m2/flank_shortcut/  saved results behind Figures 1-5 and S1-S2
  outputs/m2/q4, q6, q8/      saved results of the corrections compared in the manuscript
  local_data/annotations/.../labels.json   human side labels for the 1,000 labelled images
  analysis_protocol.txt       the frozen analysis plans, with their decision rules
  czechlynx_figure_sources.txt   the five CzechLynx photographs shown in Figure 1

Setup (Python 3.12)

    python -m venv .venv && . .venv/bin/activate
    python -m pip install '.[figures,correspondence]'
    git init -q && git add -A && git -c user.name=review -c user.email=review@example.invalid commit -qm review

Each script records the Git commit in its output, hence the local commit.
Several analyses read the CzechLynx metadata table. Download CzechLynx from
https://doi.org/10.5281/zenodo.17592004 and place czechlynx_real.csv in local_data/czechlynx/; the scripts
check its SHA-256 against the pair plan. Figure 1 also needs the five photographs listed in
czechlynx_figure_sources.txt, placed at the same dataset-relative paths under local_data/czechlynx/.

Rerunning an analysis

Scripts never overwrite a saved result. Move the saved file aside, rerun, and compare everything except the
provenance block, for example:

    mkdir -p saved && mv outputs/m2/flank_shortcut/decomposition.json saved/
    python scripts/flank_shortcut.py --decomposition
    python -c "import json,sys; a,b=(json.load(open(p)) for p in sys.argv[1:]); [d.pop('provenance',None) for d in (a,b)]; print('identical' if a==b else 'DIFFERENT')" saved/decomposition.json outputs/m2/flank_shortcut/decomposition.json

Entry points and the results they write (all under outputs/m2/)

  python scripts/flank_shortcut.py --decomposition        flank_shortcut/decomposition.json   identity-by-flank cells and flank bonus
  python scripts/flank_shortcut.py --pose-decomposition   flank_shortcut/pose_decomposition.json   skeleton side labels (needs CSV)
  python scripts/flank_shortcut.py --law                  flank_shortcut/law.json   cancellation law
  python scripts/flank_shortcut.py --erasure              flank_shortcut/erasure.json   side direction erasure (needs CSV)
  python scripts/flank_shortcut.py --erasure-replicates   flank_shortcut/erasure_replicates.npz   bootstrap draws (checks erasure.json)
  python scripts/flank_shortcut.py --probe                flank_shortcut/probe.json   strong linear side probe
  python scripts/flank_shortcut.py --side-axis            flank_shortcut/side_axis.json   side axis across species
  python scripts/flank_shortcut.py --threshold-bound      flank_shortcut/threshold_bound.json   flank-aware thresholds
  python scripts/flank_shortcut.py --retrieval            flank_shortcut/retrieval.json   ranked retrieval
  python scripts/flank_shortcut.py --cross-flank          flank_shortcut/cross_flank.json   cross-flank retrieval (needs CSV)
  python scripts/flank_shortcut.py --catalogue            flank_shortcut/catalogue.json   catalogue replay, 500 replicates
  python scripts/leopard_replication.py score             leopard_replication/report.json   leopard replication (*)
  python scripts/q8_bonus.py erasure                      q8/erasure.json   erasure in the Q8 design
  python scripts/q8_bonus.py erasure-budget               q8/erasure_budget.json   label budget (needs CSV)
  python scripts/plot_flank_shortcut.py                   flank_shortcut/figure*.pdf, .png

The held-out check (flank_shortcut.py --holdout-erasure) was allowed to run once, before which a marker file
was written; the saved holdout_erasure.json is its only run and the script refuses to run it again. Its
byte-identity check on inputs also expects the unredacted pair plan, whose local paths were rewritten here.
The MegaDescriptor decomposition (second_matcher.py decompose) checks that the pair scores were produced from
the byte-identical pair plan, so it refuses the plan with rewritten paths; its saved report is included, and
the MegaDescriptor flank contrasts are recomputed independently by flank_shortcut.py --erasure (method raw).
(*) The current leopard script also writes a descriptive recognition control that the saved report predates;
every other field matches.
The Q8 adapters (q8_bonus.py run), Q4 and Q6 need model training and are provided as saved results.
"""


def members(include_embeddings: bool) -> list[Path]:
    paths: set[Path] = set()
    for pattern in MEMBERS:
        if not include_embeddings and pattern in EMBEDDINGS:
            continue
        found = [Path(p) for p in glob.glob(str(ROOT / pattern), recursive=True) if Path(p).is_file()]
        if not found:
            raise SystemExit(f"no file matches {pattern}; restore the missing output before building")
        paths.update(found)
    return sorted(paths)


def redact(text: str) -> str:
    """Rewrite absolute paths inside the repository as repository-relative paths."""
    root = str(ROOT)
    return text.replace(root + "/", "").replace(root, ".")


def check_clean(name: str, text: str) -> None:
    match = FORBIDDEN.search(text)
    if match:
        context = text[max(0, match.start() - 60):match.end() + 60]
        raise SystemExit(f"identifying text {match.group()!r} remains in {name}: ...{context}...\n"
                         "Redact it at its source or extend redact() before building.")


def npz_bytes(name: str, path: Path) -> bytes:
    """The file unchanged, or re-saved with redacted text arrays when one holds a local path."""
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    changed = False
    for key, values in arrays.items():
        if values.dtype.kind == "U":
            redacted = np.vectorize(redact, otypes=[str])(values) if values.size else values
            check_clean(f"{name}:{key}", "\n".join(redacted.ravel().tolist()))
            if not np.array_equal(redacted, values):
                arrays[key], changed = redacted.astype(str), True
    if not changed:
        return path.read_bytes()
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def protocol_text() -> str:
    prd = (ROOT / "docs/prd.md").read_text(encoding="utf-8")
    sections = re.split(r"(?m)^(?=## )", prd)
    chosen = [s.rstrip() for s in sections if s.startswith(PROTOCOL_SECTIONS)]
    found = {prefix for prefix in PROTOCOL_SECTIONS for s in chosen if s.startswith(prefix)}
    missing = set(PROTOCOL_SECTIONS) - found
    if missing:
        raise SystemExit(f"research-plan sections not found in docs/prd.md: {sorted(missing)}")
    return "Frozen analysis plans from the project research plan\n\n" + "\n\n".join(chosen) + "\n"


def figure_sources() -> str:
    from scripts.plot_flank_shortcut import PHOTOS

    wanted = set(PHOTOS.values())
    paths = {}
    with open(PROVIDER, newline="") as handle:
        for row in csv.DictReader(handle):
            image = row["path"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
            if image in wanted:
                paths[image] = row["path"]
    if set(paths) != wanted:
        raise SystemExit(f"Figure 1 photographs missing from {PROVIDER}: {sorted(wanted - set(paths))}")
    return "".join(f"{paths[image]}\n" for image in sorted(wanted))


def build(output: Path, include_embeddings: bool) -> None:
    """Write the anonymous material into a new folder, ready to publish as an anonymised repository."""
    if os.path.lexists(output):
        raise SystemExit(f"refusing to overwrite {output}; remove it first")
    reproduce = REPRODUCE if include_embeddings else REPRODUCE.replace("\nContents\n", "\n" + WITHOUT_EMBEDDINGS_NOTE + "Contents\n", 1)
    generated = {"REPRODUCE.txt": reproduce, "analysis_protocol.txt": protocol_text(),
                 "czechlynx_figure_sources.txt": figure_sources()}
    entries: list[tuple[str, bytes]] = []
    for name, text in generated.items():
        check_clean(name, text)
        entries.append((name, text.encode("utf-8")))
    for path in members(include_embeddings):
        name = path.relative_to(ROOT).as_posix()
        if path.suffix in TEXT_SUFFIXES:
            text = redact(path.read_text(encoding="utf-8"))
            if path.suffix == ".json":
                json.loads(text)
            check_clean(name, text)
            entries.append((name, text.encode("utf-8")))
        elif path.suffix == ".npz":
            entries.append((name, npz_bytes(name, path)))
        else:
            raise SystemExit(f"no anonymity check defined for {name}")
    partial = output.with_name(output.name + ".partial")
    for name, data in entries:
        path = partial / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    partial.rename(output)
    print(f"Wrote {output} ({len(entries)} files, {sum(len(d) for _, d in entries) / 1e6:.1f} MB)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--without-embeddings", action="store_true",
                        help="leave out the frozen embeddings to keep the shared material small")
    args = parser.parse_args(argv)
    build(args.output, include_embeddings=not args.without_embeddings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

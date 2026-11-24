"""Draw the flank-shortcut figure: matcher score distributions by identity and flank (FIT and TUNE).

Reads the same inputs as scripts/flank_shortcut.py and the recognition statistics from its report, and writes
outputs/m2/flank_shortcut/figure.pdf and figure.png. Requires the "figures" extra (matplotlib).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pferi.flank_shortcut import DIFFERENT_IDENTITY, SAME_IDENTITY, most_probable_categories  # noqa: E402

THRESHOLD = 0.22459454708274787
GROUPS = (  # (identity class, category, label, colour, line style)
    (SAME_IDENTITY, "SAME_FLANK", "Same lynx, same flank", "#1b7837", "-"),
    (SAME_IDENTITY, "OPPOSITE_FLANK", "Same lynx, opposite flank", "#d95f02", "-"),
    (DIFFERENT_IDENTITY, "SAME_FLANK", "Different lynx, same flank", "#7570b3", "-"),
    (DIFFERENT_IDENTITY, "OPPOSITE_FLANK", "Different lynx, opposite flank", "#999999", "--"),
)
EDGES = np.linspace(-0.1, 0.9, 41)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=ROOT / "outputs/m2/pair_scoring/scores.json")
    parser.add_argument("--predictions", type=Path, default=ROOT / "outputs/m2/side_estimator/predictions.json")
    parser.add_argument("--out-of-fold", type=Path, default=ROOT / "outputs/m2/side_estimator/fit_out_of_fold.json")
    parser.add_argument("--report", type=Path, default=ROOT / "outputs/m2/flank_shortcut/report.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/m2/flank_shortcut")
    args = parser.parse_args(argv)

    scores = json.loads(args.scores.read_bytes())["pairs"]
    report = json.loads(args.report.read_bytes())["roles"]
    sources = {"FIT": json.loads(args.out_of_fold.read_bytes()), "TUNE": json.loads(args.predictions.read_bytes())}

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, constrained_layout=True)
    for axis, (role, source) in zip(axes, sources.items()):
        pairs = [pair for pair in scores if pair["role"] == role]
        predictions = {record["image_id"]: record for record in source["predictions"]}
        categories = most_probable_categories(pairs, predictions)
        for identity_class, category, label, colour, style in GROUPS:
            values = [pair["score"] for pair, assigned in zip(pairs, categories)
                      if pair["pair_class"] == identity_class and assigned == category]
            axis.hist(values, bins=EDGES, density=True, histtype="step", linewidth=1.6, color=colour,
                      linestyle=style, label=f"{label} (n = {len(values):,})")
        axis.axvline(THRESHOLD, color="black", linewidth=0.8, linestyle=":")
        axis.text(THRESHOLD + 0.01, 0.97, "frozen threshold", transform=axis.get_xaxis_transform(),
                  fontsize=7.5, va="top")
        result = report[role]
        axis.set_title(f"{role}: same-flank recognition {result['control']['point']:.2f}, "
                       f"cross-flank {result['point']:.2f}", fontsize=9)
        axis.set_xlabel("MiewID cosine score")
        axis.set_xlim(EDGES[0], EDGES[-1])
    axes[0].set_ylabel("Density")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, [label.split(" (n")[0] for label in labels], loc="outside lower center", ncol=2,
                  frameon=False)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [args.output_dir / "figure.pdf", args.output_dir / "figure.png"]
    for path in outputs:
        figure.savefig(path, dpi=300, metadata={"CreationDate": None} if path.suffix == ".pdf" else None)
    print(json.dumps({"figures": [str(path) for path in outputs]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

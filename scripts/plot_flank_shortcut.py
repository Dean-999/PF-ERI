"""Draw the flank-shortcut figures (FIT and TUNE; requires the "figures" extra, matplotlib).

Default: matcher score distributions by identity and flank, from the same inputs as scripts/flank_shortcut.py
and its report, written to outputs/m2/flank_shortcut/figure.pdf and figure.png. With --decomposition: the
identity-by-flank decomposition, drawn only from outputs/m2/flank_shortcut/decomposition.json and written to
decomposition_figure.pdf and decomposition_figure.png.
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


CELL_LABELS = (("SS", "Same lynx,\nsame flank"), ("SO", "Same lynx,\nopposite flank"),
               ("DS", "Different lynx,\nsame flank"), ("DO", "Different lynx,\nopposite flank"))
CELL_COLOURS = {"SS": "#1b7837", "SO": "#d95f02", "DS": "#7570b3", "DO": "#999999"}
POINTS = (  # (analysis, label, marker, colour)
    ("primary_FIT", "Lynx, MiewID, FIT", "o", "#7570b3"), ("primary_TUNE", "Lynx, MiewID, TUNE", "s", "#7570b3"),
    ("leopard", "Leopard, MiewID", "D", "#d95f02"),
    ("dinov2_FIT", "Lynx, DINOv2-S, FIT", "o", "#999999"), ("dinov2_TUNE", "Lynx, DINOv2-S, TUNE", "s", "#999999"),
)


def decomposition_figure(report_path: Path, output_dir: Path) -> list[Path]:
    """Panel A: share proposed SAME per cell; panel B: stranger flank effect against cross-flank identity."""
    analyses = json.loads(report_path.read_bytes())["analyses"]
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.1), constrained_layout=True,
                                         gridspec_kw={"width_ratios": (1.25, 1)})
    width = 0.38
    for offset, role in ((-width / 2, "FIT"), (width / 2, "TUNE")):
        cells = analyses[f"primary_{role}"]["decision_cells"]
        for position, (cell, _) in enumerate(CELL_LABELS):
            entry = cells[cell]
            low, high = entry["interval_95"]
            left.bar(position + offset, entry["point"], width * 0.92, color=CELL_COLOURS[cell],
                     alpha=1.0 if role == "FIT" else 0.55, edgecolor="none")
            left.errorbar(position + offset, entry["point"], yerr=[[entry["point"] - low], [high - entry["point"]]],
                          color="black", linewidth=0.8, capsize=2)
    left.set_xticks(range(4), [label for _, label in CELL_LABELS], fontsize=7.5)
    left.set_ylabel("Share proposed SAME at the frozen threshold")
    left.set_ylim(0, 1)
    left.set_title("A  Lynx pairs (darker FIT, lighter TUNE)", loc="left", fontsize=9)
    stranger = [analyses[f"primary_{role}"]["decision"]["flank_among_strangers"]["point"] for role in ("FIT", "TUNE")]
    left.plot([2, 2, 3, 3], [0.66, 0.69, 0.69, 0.36], color="black", linewidth=0.7)
    left.text(2.5, 0.71, f"stranger flank bonus\n+{min(stranger):.2f} to +{max(stranger):.2f}", ha="center",
              va="bottom", fontsize=7.5)

    limit = 0
    for name, label, marker, colour in POINTS:
        score = analyses[name]["score"]
        x, y = score["flank_among_strangers"], score["cross_flank_identity"]
        right.errorbar(x["point"], y["point"],
                       xerr=[[x["point"] - x["interval_95"][0]], [x["interval_95"][1] - x["point"]]],
                       yerr=[[y["point"] - y["interval_95"][0]], [y["interval_95"][1] - y["point"]]],
                       fmt=marker, color=colour, markersize=5, linewidth=0.8, capsize=2, label=label)
        limit = max(limit, x["interval_95"][1], y["interval_95"][1])
    limit *= 1.1
    right.plot([0, limit], [0, limit], color="black", linewidth=0.8, linestyle=":")
    right.text(limit * 0.62, limit * 0.55, "bonus cancels identity", rotation=45, ha="center", va="bottom",
               fontsize=7, rotation_mode="anchor")
    right.set_xlim(0, limit)
    right.set_ylim(0, limit)
    right.set_xlabel("Stranger flank bonus (mean cosine, DS − DO)")
    right.set_ylabel("Cross-flank identity (mean cosine, SO − DO)")
    right.set_title("B  Bonus against cross-flank identity", loc="left", fontsize=9)
    right.legend(fontsize=6.5, frameon=False, loc="lower right")

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [output_dir / "decomposition_figure.pdf", output_dir / "decomposition_figure.png"]
    for path in outputs:
        figure.savefig(path, dpi=300, metadata={"CreationDate": None} if path.suffix == ".pdf" else None)
    return outputs


def _rank(entry):
    return entry["cross_flank_identity"]["point"], entry["flank_among_strangers"]["point"], entry["shortcut"]["point"]


def plane_figure(output_dir: Path) -> list[Path]:
    """Every matcher, species and correction on the plane of bonus against cross-flank identity (T1 contours).

    Drawn only from saved reports: law.json, holdout_erasure.json, side_axis.json and the Q8 reports.
    """
    from statistics import NormalDist

    normal = NormalDist()
    law = json.loads((output_dir / "law.json").read_bytes())["rows"]
    rows = {**law["discovery"], **law["test"]}
    holdout = json.loads((output_dir / "holdout_erasure.json").read_bytes())["rank_contrasts"]["methods"]
    leopard = json.loads((output_dir / "side_axis.json").read_bytes())["part_a"][
        "own_species_cross_fitted_leopard"]["contrasts"]["methods"]
    q8_dir = ROOT / "outputs/m2/q8"
    q8 = json.loads((q8_dir / "report.json").read_bytes())["bonus_endpoint"]["methods"]
    q8_erasure = json.loads((q8_dir / "erasure.json").read_bytes())["bonus_endpoint"]["methods"]

    figure, axes = plt.subplots(1, 2, figsize=(7.2, 4.6), sharey=True, constrained_layout=True)
    x_range, y_range = (0.40, 0.80), (0.60, 0.92)
    grid_x, grid_y = np.meshgrid(np.linspace(*x_range, 200), np.linspace(*y_range, 200))
    phi = np.vectorize(lambda x, y: normal.cdf(normal.inv_cdf(y) - normal.inv_cdf(x)))(grid_x, grid_y)
    for axis in axes:
        axis.contourf(grid_x, grid_y, phi, levels=[0, 0.5], colors=["#f2e6e6"])
        lines = axis.contour(grid_x, grid_y, phi, levels=[0.4, 0.6, 0.7, 0.8, 0.9], colors="#bbbbbb",
                             linewidths=0.6)
        axis.clabel(lines, levels=[0.6, 0.7, 0.8, 0.9], fmt=lambda v: f"Φ = {v:.1f}", fontsize=6)
        axis.contour(grid_x, grid_y, phi, levels=[0.5], colors="black", linewidths=1.0, linestyles="--")
        axis.text(0.745, 0.765, "Φ = 0.5 (chance)", rotation=45, rotation_mode="anchor", fontsize=6.5,
                  ha="center", va="bottom")
        axis.text(0.785, 0.615, "cross-flank matching\nbelow chance", fontsize=6.5, ha="right", va="bottom",
                  color="#8c4a4a")
        axis.set_xlim(*x_range)
        axis.set_ylim(*y_range)
        axis.set_xlabel("Flank bonus among strangers, P(DS > DO)")
    axes[0].set_ylabel("Cross-flank identity signal, P(SO > DO)")

    points = (("MiewID S1 FIT", "Lynx, MiewID", "o", "#7570b3"), ("MiewID S1 TUNE", None, "s", "#7570b3"),
              ("Leopard MiewID", "Leopard, MiewID", "D", "#d95f02"),
              ("MegaDescriptor S1 FIT", "Lynx, MegaDescriptor", "o", "#1b7837"),
              ("MegaDescriptor S1 TUNE", None, "s", "#1b7837"),
              ("DINOv2 FIT", "Lynx, DINOv2-S", "o", "#999999"), ("DINOv2 TUNE", None, "s", "#999999"))
    for name, label, marker, colour in points:
        row = rows[name]
        axes[0].plot(row["flank_among_strangers"], row["cross_flank_identity"], marker, color=colour,
                     markersize=6, label=label, linestyle="none")
    axes[0].legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2)
    axes[0].set_title("A  Matchers and species", loc="left", fontsize=8.5)

    def arrow(axis, start, end, colour, label, marker="o"):
        (y0, x0, _), (y1, x1, _) = _rank(start), _rank(end)
        axis.annotate("", xy=(x1, y1), xytext=(x0, y0),
                      arrowprops={"arrowstyle": "-|>", "color": colour, "linewidth": 1.2, "shrinkA": 3, "shrinkB": 3})
        axis.plot(x1, y1, marker, color=colour, markersize=5, label=label)

    axes[1].plot(_rank(q8["raw"])[1], _rank(q8["raw"])[0], "o", color="black", markersize=6,
                 label="Raw MiewID, development folds")
    arrow(axes[1], q8["raw"], q8["residual"], "#999999", "Triplet-only adapter")
    arrow(axes[1], q8["raw"], q8["c1"], "#e6ab02", "Flank-aware thresholds")
    arrow(axes[1], q8["raw"], q8["c2"], "#7570b3", "Rank-parity adapter (trained)")
    arrow(axes[1], q8["raw"], q8_erasure["erasure"], "#1b7837", "Erasure, development folds (no training)")
    axes[1].plot(_rank(holdout["raw"])[1], _rank(holdout["raw"])[0], "^", color="black", markersize=6,
                 label="Raw MiewID, held-out lynx")
    arrow(axes[1], holdout["raw"], holdout["erasure"], "#1b7837", "Erasure, held-out lynx", "^")
    axes[1].plot(_rank(leopard["raw"])[1], _rank(leopard["raw"])[0], "D", color="#d95f02", markersize=5,
                 label="Raw MiewID, leopard")
    arrow(axes[1], leopard["raw"], leopard["erased"], "#1b7837", "Erasure, leopard (cross-fitted)", "D")
    handles, labels = axes[1].get_legend_handles_labels()
    keep = [(h, l) for h, l in zip(handles, labels) if l and not l.startswith("_")]
    axes[1].legend(*zip(*keep), fontsize=6.2, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2)
    axes[1].set_title("B  Corrections of MiewID", loc="left", fontsize=8.5)

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [output_dir / "plane_figure.pdf", output_dir / "plane_figure.png"]
    for path in outputs:
        figure.savefig(path, dpi=300, metadata={"CreationDate": None} if path.suffix == ".pdf" else None)
    return outputs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=ROOT / "outputs/m2/pair_scoring/scores.json")
    parser.add_argument("--predictions", type=Path, default=ROOT / "outputs/m2/side_estimator/predictions.json")
    parser.add_argument("--out-of-fold", type=Path, default=ROOT / "outputs/m2/side_estimator/fit_out_of_fold.json")
    parser.add_argument("--report", type=Path, default=ROOT / "outputs/m2/flank_shortcut/report.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/m2/flank_shortcut")
    parser.add_argument("--decomposition", action="store_true",
                        help="draw the identity-by-flank decomposition figure from decomposition.json")
    parser.add_argument("--plane", action="store_true",
                        help="draw the bonus against cross-flank identity plane from the saved reports")
    args = parser.parse_args(argv)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    if args.plane:
        outputs = plane_figure(args.output_dir)
        print(json.dumps({"figures": [str(path) for path in outputs]}))
        return 0
    if args.decomposition:
        outputs = decomposition_figure(args.output_dir / "decomposition.json", args.output_dir)
        print(json.dumps({"figures": [str(path) for path in outputs]}))
        return 0

    scores = json.loads(args.scores.read_bytes())["pairs"]
    report = json.loads(args.report.read_bytes())["roles"]
    sources = {"FIT": json.loads(args.out_of_fold.read_bytes()), "TUNE": json.loads(args.predictions.read_bytes())}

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

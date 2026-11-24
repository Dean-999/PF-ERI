"""Draw the flank-shortcut figure: matcher score distributions by identity and flank (FIT and TUNE).

Reads the same inputs as scripts/flank_shortcut.py and writes outputs/m2/flank_shortcut/figure.svg. Plain SVG,
so no plotting library is needed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pferi.flank_shortcut import DIFFERENT_IDENTITY, SAME_IDENTITY, most_probable_categories  # noqa: E402

THRESHOLD = 0.22459454708274787
GROUPS = (  # (identity class, category, label, colour, dashed)
    (SAME_IDENTITY, "SAME_FLANK", "Same lynx, same flank", "#1b7837", False),
    (SAME_IDENTITY, "OPPOSITE_FLANK", "Same lynx, opposite flank", "#d95f02", False),
    (DIFFERENT_IDENTITY, "SAME_FLANK", "Different lynx, same flank", "#7570b3", False),
    (DIFFERENT_IDENTITY, "OPPOSITE_FLANK", "Different lynx, opposite flank", "#888888", True),
)
EDGES = np.linspace(-0.2, 0.9, 45)
PANEL_W, PANEL_H, LEFT, TOP, GAP = 420, 260, 60, 40, 50


def _panel(x0: float, title: str, groups: dict, peak: float) -> list[str]:
    def px(value: float) -> float:
        return x0 + (value - EDGES[0]) / (EDGES[-1] - EDGES[0]) * PANEL_W

    def py(density: float) -> float:
        return TOP + PANEL_H - density / peak * PANEL_H

    parts = [f'<text x="{x0 + PANEL_W / 2}" y="{TOP - 14}" text-anchor="middle" font-size="15" '
             f'font-weight="bold">{title}</text>',
             f'<line x1="{x0}" y1="{TOP + PANEL_H}" x2="{x0 + PANEL_W}" y2="{TOP + PANEL_H}" stroke="black"/>',
             f'<line x1="{x0}" y1="{TOP}" x2="{x0}" y2="{TOP + PANEL_H}" stroke="black"/>']
    for tick in (-0.2, 0.0, 0.2, 0.4, 0.6, 0.8):
        parts.append(f'<line x1="{px(tick)}" y1="{TOP + PANEL_H}" x2="{px(tick)}" y2="{TOP + PANEL_H + 5}" '
                     f'stroke="black"/><text x="{px(tick)}" y="{TOP + PANEL_H + 19}" text-anchor="middle" '
                     f'font-size="12">{tick:.1f}</text>')
    parts.append(f'<line x1="{px(THRESHOLD)}" y1="{TOP}" x2="{px(THRESHOLD)}" y2="{TOP + PANEL_H}" '
                 f'stroke="black" stroke-dasharray="2,3"/><text x="{px(THRESHOLD) + 4}" y="{TOP + 12}" '
                 f'font-size="11">threshold</text>')
    for (identity_class, category, _, colour, dashed) in GROUPS:
        density = groups[(identity_class, category)]
        points = " ".join(f"{px(edge):.1f},{py(value):.1f}" for left, right, value in
                          zip(EDGES[:-1], EDGES[1:], density) for edge in (left, right))
        dash = ' stroke-dasharray="5,4"' if dashed else ""
        parts.append(f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="2.2"{dash}/>')
    parts.append(f'<text x="{x0 + PANEL_W / 2}" y="{TOP + PANEL_H + 38}" text-anchor="middle" font-size="13">'
                 f'MiewID cosine score</text>')
    return parts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=ROOT / "outputs/m2/pair_scoring/scores.json")
    parser.add_argument("--predictions", type=Path, default=ROOT / "outputs/m2/side_estimator/predictions.json")
    parser.add_argument("--out-of-fold", type=Path, default=ROOT / "outputs/m2/side_estimator/fit_out_of_fold.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/m2/flank_shortcut/figure.svg")
    args = parser.parse_args(argv)

    scores = json.loads(args.scores.read_bytes())["pairs"]
    sources = {"FIT": json.loads(args.out_of_fold.read_bytes()), "TUNE": json.loads(args.predictions.read_bytes())}
    panels = {}
    for role, source in sources.items():
        pairs = [pair for pair in scores if pair["role"] == role]
        predictions = {record["image_id"]: record for record in source["predictions"]}
        categories = most_probable_categories(pairs, predictions)
        panels[role] = {
            (identity_class, category): np.histogram(
                [pair["score"] for pair, assigned in zip(pairs, categories)
                 if pair["pair_class"] == identity_class and assigned == category], bins=EDGES, density=True)[0]
            for identity_class, category, *_ in GROUPS
        }
    peak = 1.05 * max(float(density.max()) for groups in panels.values() for density in groups.values())

    width = LEFT + 2 * PANEL_W + GAP + 20
    height = TOP + PANEL_H + 120
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}" style="max-width:100%;height:auto" '
             f'font-family="Helvetica, Arial, sans-serif">', f'<rect width="{width}" height="{height}" fill="white"/>',
             f'<text x="18" y="{TOP + PANEL_H / 2}" font-size="13" text-anchor="middle" '
             f'transform="rotate(-90 18 {TOP + PANEL_H / 2})">Density</text>']
    for position, role in enumerate(("FIT", "TUNE")):
        parts += _panel(LEFT + position * (PANEL_W + GAP), f"{role} (development identities)", panels[role], peak)
    for position, (_, _, label, colour, dashed) in enumerate(GROUPS):
        x = LEFT + (position % 2) * 330
        y = TOP + PANEL_H + 62 + (position // 2) * 22
        dash = ' stroke-dasharray="5,4"' if dashed else ""
        parts.append(f'<line x1="{x}" y1="{y - 4}" x2="{x + 28}" y2="{y - 4}" stroke="{colour}" '
                     f'stroke-width="2.2"{dash}/><text x="{x + 36}" y="{y}" font-size="13">{label}</text>')
    parts.append("</svg>")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(json.dumps({"figure": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

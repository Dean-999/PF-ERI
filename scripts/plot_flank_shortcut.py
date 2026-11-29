"""Draw the manuscript figures (Figures 1-5, S1, S2) from saved results; requires the "figures" extra.

Every number comes from the saved reports under outputs/m2 (and the per-pair scores and bootstrap replicates
written by scripts/flank_shortcut.py); nothing is recomputed from embeddings. Figure 1 also reads the CzechLynx
photographs (CC BY 4.0) under local_data/czechlynx. Figures are written to outputs/m2/flank_shortcut/ as
figure1.pdf ... figure5.pdf, figureS1.pdf and figureS2.pdf, each with a PNG copy.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm  # noqa: E402
from matplotlib.font_manager import FontProperties, findfont  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pferi.flank_shortcut import DIFFERENT_IDENTITY, SAME_IDENTITY, most_probable_categories  # noqa: E402

M2 = ROOT / "outputs/m2"
FLANK = M2 / "flank_shortcut"
GROUPS = ((SAME_IDENTITY, "SAME_FLANK"), (SAME_IDENTITY, "OPPOSITE_FLANK"),
          (DIFFERENT_IDENTITY, "SAME_FLANK"), (DIFFERENT_IDENTITY, "OPPOSITE_FLANK"))
SPLITS = (("FIT", "D1", "fit_out_of_fold.json"), ("TUNE", "D2", "predictions.json"))
# The four data colours used throughout the paper.
BLUE, LIGHT_BLUE, GREEN, LIGHT_GREEN = "#367DB0", "#9DC7DD", "#3D9F3C", "#9ED17B"
PAIR_COLORS = (BLUE, LIGHT_BLUE, GREEN, LIGHT_GREEN)


def load_json(path):
    return json.loads(path.read_bytes())


CELLS = ("SS", "SO", "DS", "DO")
MATCHERS = {"MiewID": BLUE, "MegaDescriptor": GREEN}
DIRECTIONS = (("FIT_to_TUNE", "-"), ("TUNE_to_FIT", "--"))
BONUS, IDENTITY, RECOGNITION, PHI = (
    "flank_among_strangers", "cross_flank_identity", "recognition_control", "shortcut",
)
CHANCE = 0.5


def report(name, path=FLANK):
    return load_json(path / f"{name}.json")


def estimates(entries):
    points = np.array([item["point"] for item in entries], dtype=float)
    intervals = np.array([item.get("interval_95") or (np.nan, np.nan) for item in entries])
    return points, intervals.T


def saved_score_cells(decomposition):
    """Group saved MiewID scores using the saved side-estimator probabilities."""
    pairs = report("pair_scoring/scores", M2)["pairs"]
    score_cells = {}
    for role, split, filename in SPLITS:
        fold_pairs = [pair for pair in pairs if pair["role"] == role]
        source = load_json(M2 / "side_estimator" / filename)
        predictions = {record["image_id"]: record for record in source["predictions"]}
        categories = most_probable_categories(fold_pairs, predictions)
        groups = tuple(
            np.array([pair["score"] for pair, assigned in zip(fold_pairs, categories, strict=True)
                      if pair["pair_class"] == identity and assigned == category])
            for identity, category, *_ in GROUPS
        )
        saved = decomposition[f"primary_{role}"]
        failures = []
        for cell, values in zip(CELLS, groups, strict=True):
            count = saved["pairs"][cell]
            if len(values) != count or not len(values):
                failures.append(f"{cell} pair count saved={count}, observed={len(values)}")
                continue
            rate = float(np.mean(values >= saved["threshold"]))
            expected = saved["decision_cells"][cell]["point"]
            if not np.isclose(rate, expected, rtol=0, atol=1e-9):
                failures.append(f"{cell} pass rate saved={expected:.17g}, observed={rate:.17g}")
        score_cells[role] = None if failures else groups
        if failures:
            print(f"FAIL {split} saved-score check", *failures, sep=" | ")
        else:
            print(f"PASS {split} saved-score check (pair counts and frozen-threshold pass rates)")
    return score_cells


def hero(*, left=0.12, right=0.96, top=0.95):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    fig.subplots_adjust(left=left, right=right, bottom=0.14, top=top)
    ax.tick_params(direction="out", length=3, width=0.6, pad=3)
    return fig, ax


def figure2(scores_by_role, decomposition):
    fig, ax = hero(left=0.233, right=0.735, top=0.90)
    summaries = [decomposition[f"primary_{role}"] for role, _, _ in SPLITS]
    threshold = summaries[0]["threshold"]
    if any(summary["threshold"] != threshold for summary in summaries):
        raise ValueError("The saved folds do not share one frozen threshold")
    if any(scores_by_role[role] is None for role, _, _ in SPLITS):
        raise ValueError("Saved scores did not match the decomposition cells")

    phrases = ("Same lynx, same flank", "Same lynx, opposite flank",
               "Different lynx, same flank", "Different lynx, opposite flank")
    rows = np.arange(len(CELLS))[::-1]
    rng = np.random.default_rng(0)
    for (role, _, _), side, alpha in zip(SPLITS, (1, -1), (0.55, 0.30), strict=True):
        for y, color, values in zip(rows, PAIR_COLORS, scores_by_role[role], strict=True):
            violin = ax.violinplot(values, positions=[y], widths=0.71, orientation="horizontal",
                                   side="high" if side > 0 else "low", points=180,
                                   bw_method="scott", showextrema=False)["bodies"][0]
            violin.set(facecolor=color, edgecolor=color, linewidth=0.5, alpha=alpha)
            strip = y + side * rng.uniform(0.018, 0.047, size=len(values))
            ax.scatter(values, strip, s=1.3, color=color, alpha=0.23, linewidths=0, zorder=3)
            ax.vlines(np.median(values), y + side * 0.012, y + side * 0.115,
                      color=color, linewidth=1.35, zorder=4)

    all_scores = np.concatenate([values for groups in scores_by_role.values() for values in groups])
    xmin, xmax = all_scores.min() - 0.025, all_scores.max() + 0.025
    ax.axvspan(threshold, xmax, color=LIGHT_BLUE, alpha=0.10, lw=0, zorder=0)
    ax.axvline(threshold, color="black", linestyle=":", lw=0.7, zorder=1)
    ax.text(threshold, 1.018, "Frozen threshold", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=7)
    ax.text(1.0, 1.018, "D1 above · D2 below", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7)

    ax.set(xlim=(xmin, xmax), ylim=(-0.54, 3.54), xlabel="Cosine score",
           yticks=rows, yticklabels=[f"{cell}\n{phrase}" for cell, phrase in zip(CELLS, phrases, strict=True)])
    ax.tick_params(axis="y", pad=7)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.text(1.03, 1.018, "Pass rate\nD1 / D2", transform=ax.transAxes, va="bottom", fontsize=7)
    row_transform = ax.get_yaxis_transform()
    for y, cell in zip(rows, CELLS, strict=True):
        rates = [summary["decision_cells"][cell]["point"] for summary in summaries]
        ax.text(1.03, y, " / ".join(f"{rate:.0%}" for rate in rates), transform=row_transform,
                va="center", fontsize=7)

    decisions = summaries[0]["decision_cells"]
    ratio = decisions["DS"]["point"] / decisions["DO"]["point"]
    differences = [abs(summary["score_cells"]["SO"]["point"] - summary["score_cells"]["DS"]["point"])
                   for summary in summaries]
    brackets = (
        (2, 1.06, f"SO ≈ DS\nMean cosine gap\n{differences[0]:.5f} / {differences[1]:.5f}"),
        (0.94, 0, f"DS passes {ratio:.1f}×\nas often as DO\n(D1)"),
    )
    for upper, lower, label in brackets:
        ax.plot([1.215, 1.23, 1.23, 1.215], [upper, upper, lower, lower],
                transform=row_transform, clip_on=False, color="black", lw=0.55)
        ax.text(1.25, (upper + lower) / 2, label, transform=row_transform,
                va="center", fontsize=7)
    return fig


DIVERGING = LinearSegmentedColormap.from_list(
    "mint_diverging", [GREEN, LIGHT_GREEN, "white", LIGHT_BLUE, BLUE])
SEQUENTIAL = LinearSegmentedColormap.from_list("mint_sequential", ["white", LIGHT_BLUE, BLUE])
# Rank probabilities in Figures 3 and S1: green near chance, blue far above it.
GREEN_TO_BLUE = LinearSegmentedColormap.from_list(
    "green_to_blue", [(0, GREEN), (0.25, LIGHT_GREEN), (0.45, "#EEF6E6"), (0.65, LIGHT_BLUE), (1, BLUE)])
PROBABILITY_NORM = Normalize(0.40, 0.95)

# Law rows grouped as the paper discusses them; names map saved keys to paper names.
LAW_GROUPS = (
    ("Lynx · MiewID", (
        ("MiewID S1 FIT", "Side estimator, D1"), ("MiewID S1 TUNE", "Side estimator, D2"),
        ("Human categories", "Observer sides"),
        ("MiewID skeleton FIT", "Skeleton sides, D1"), ("MiewID skeleton TUNE", "Skeleton sides, D2"),
        ("MiewID skeleton FIT_and_TUNE", "Skeleton sides, D1 + D2"),
        ("Different traps FIT", "Different camera traps, D1"),
        ("Different traps TUNE", "Different camera traps, D2"),
    )),
    ("Lynx · other matchers", (
        ("MegaDescriptor S1 FIT", "MegaDescriptor, D1"), ("MegaDescriptor S1 TUNE", "MegaDescriptor, D2"),
        ("MegaDescriptor skeleton FIT", "MegaDescriptor, skeleton sides, D1"),
        ("MegaDescriptor skeleton TUNE", "MegaDescriptor, skeleton sides, D2"),
        ("MegaDescriptor skeleton FIT_and_TUNE", "MegaDescriptor, skeleton sides, D1 + D2"),
        ("DINOv2 FIT", "DINOv2-S, D1"), ("DINOv2 TUNE", "DINOv2-S, D2"),
    )),
    ("Leopard · MiewID", (("Leopard MiewID", "Leopards"),)),
    ("Lynx · MiewID corrected", (
        ("Erased MiewID FIT", "Side direction erased, D1"),
        ("Erased MiewID TUNE", "Side direction erased, D2"),
        ("Q8 C2", "Rank-parity adapter"), ("Q8 C1", "Flank-aware thresholds"),
        ("Q8 Q6 control", "Triplet-only adapter"), ("Q6 residual adapter", "Residual adapter"),
        ("Q6 Q4 head", "Linear flank-aware head"),
    )),
)


def figure3(law):
    rows = {**law["discovery"], **law["test"]}
    listed = [key for _, members in LAW_GROUPS for key, _ in members]
    if sorted(listed) != sorted(rows):
        raise ValueError(f"Law rows not placed: {sorted(set(rows) ^ set(listed))}")
    columns = ((BONUS, "Flank\nbonus"), (IDENTITY, "Cross-flank\nidentity"),
               (PHI, "Cross-flank\nmatching Φ"), ("phi_predicted", "Φ predicted\nby the law"))
    layout, y = [], 0.0
    for group, members in LAW_GROUPS:
        layout.append((y, group, None, None))
        y += 0.85
        for key, label in members:
            layout.append((y, label, key, rows[key]))
            y += 1
        y += 0.35
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    fig.subplots_adjust(left=0.33, right=0.86, top=0.97, bottom=0.02)
    norm, palette = PROBABILITY_NORM, GREEN_TO_BLUE
    for column, (metric, title) in enumerate(columns):
        ax.text(column, -1.25, title, ha="center", va="bottom", fontsize=7)
    ax.axvspan(1.5, 3.5, color=LIGHT_BLUE, alpha=0.10, lw=0)
    for y, label, key, row in layout:
        if row is None:
            ax.text(-0.75, y, label, ha="right", va="center", fontweight="bold")
            continue
        discovery = key in law["discovery"]
        ax.text(-0.75, y, label, ha="right", va="center", color="black")
        if discovery:
            ax.plot(-0.55, y, marker="o", markersize=2.6, color=BLUE)
        for column, (metric, _) in enumerate(columns):
            value = row[metric]
            ax.scatter(column, y, s=14 + 520 * abs(value - CHANCE), c=[palette(norm(value))],
                       edgecolors="white", linewidths=0.4, zorder=3)
        ax.text(3.75, y, f"{row['error']:+.3f}".replace("-", "−"), va="center", fontsize=6.5)
    ax.text(3.75, -1.25, "Law\nerror", ha="left", va="bottom", fontsize=7)
    ax.set(xlim=(-0.6, 4.3), ylim=(y + 0.4, -1.6))
    ax.set_axis_off()

    bar = fig.add_axes([0.885, 0.50, 0.015, 0.30])
    gradient = np.linspace(0.40, 0.95, 256)[:, None]
    bar.imshow(gradient, aspect="auto", cmap=palette, norm=norm, origin="lower",
               extent=(0, 1, 0.40, 0.95))
    bar.set_xticks([])
    bar.yaxis.tick_right()
    bar.set_yticks((0.4, 0.5, 0.6, 0.7, 0.8, 0.9))
    bar.tick_params(labelsize=6, length=2, pad=1)
    for spine in bar.spines.values():
        spine.set_visible(False)
    bar.set_title("Rank\nprobability", fontsize=6.5, loc="left", pad=4)
    fig.text(0.885, 0.455, "0.5 = chance\nLarger dot =\nfarther from chance", fontsize=6, va="top")
    fig.text(0.885, 0.345, "●  discovery\n    condition", fontsize=6, va="top", color=BLUE)
    return fig


DOSES = ("raw", "erased_0.25", "erased_0.5", "erased_0.75", "erased_1.0")
STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)
SERIES = ((BONUS, "Flank bonus", 0), (RECOGNITION, "Within-flank recognition", 1),
          (PHI, "Cross-flank matching Φ", 2))


def darker(color, factor=0.68):
    """The same hue, darker: the outline that keeps a small estimate marker visible on its cloud."""
    return tuple(channel * factor for channel in matplotlib.colors.to_rgb(color))


def blend(light, dark, share=0.5):
    """A tone between the light and dark colour of one hue."""
    a, b = (np.array(matplotlib.colors.to_rgb(color)) for color in (light, dark))
    return tuple((1 - share) * a + share * b)


def shade(metric, light, dark):
    return {BONUS: light, RECOGNITION: blend(light, dark), PHI: dark}[metric]


def figure4(probe, erasure, leopard):
    with np.load(FLANK / "erasure_replicates.npz", allow_pickle=False) as stored:
        replicates = {key: stored[key] for key in stored.files if key != "provenance"}
    panels = (("MiewID", "MiewID_human_FIT_to_TUNE", LIGHT_BLUE, BLUE),
              ("MegaDescriptor", "MegaDescriptor_human_FIT_to_TUNE", LIGHT_GREEN, GREEN))
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 6.4), sharex=True,
                             gridspec_kw={"height_ratios": (1.35, 1)})
    fig.subplots_adjust(left=0.13, right=0.97, top=0.97, bottom=0.09, hspace=0.10)
    jitter = np.random.default_rng(0)
    offsets = (-0.04, 0.0, 0.04)
    for ax, (matcher, name, light, dark) in zip(axes, panels, strict=True):
        contrasts = erasure[name]["contrasts"]
        limit = erasure[name]["control"]["delta_99th_percentile"]
        ax.axhspan(-limit, 0, color=light, alpha=0.35, lw=0, zorder=0)
        ax.axhline(0, color="black", lw=0.6, zorder=1)
        handles = []
        for metric, label, slot in SERIES:
            color = shade(metric, light, dark)
            points, lows, highs = [], [], []
            for x, dose in zip(STRENGTHS, DOSES, strict=True):
                xs = x + offsets[slot]
                if dose == "raw":
                    points.append(0.0)
                    lows.append(0.0)
                    highs.append(0.0)
                    continue
                draws = replicates[f"{name}/{dose}/{metric}"] - replicates[f"{name}/raw/{metric}"]
                ax.scatter(xs + jitter.uniform(-0.016, 0.016, len(draws)), draws, s=2.4, color=color,
                           alpha=0.05, linewidths=0, zorder=2, rasterized=True)
                saved = contrasts["difference_from_reference"][dose][metric]
                points.append(saved["point"])
                lows.append(saved["interval_95"][0])
                highs.append(saved["interval_95"][1])
            xs = np.array(STRENGTHS) + offsets[slot]
            points, lows, highs = map(np.array, (points, lows, highs))
            ax.plot(xs, points, linestyle="--", color=color, lw=0.9, zorder=3)
            ax.errorbar(xs, points, yerr=(points - lows, highs - points), fmt="none", ecolor=color,
                        elinewidth=1.0, capsize=2.4, capthick=1.0, zorder=4)
            handle = ax.scatter(xs, points, s=20, zorder=5, color=color, edgecolors=[darker(color)], linewidths=0.8)
            handles.append((handle, label))
        band = Rectangle((0, 0), 1, 1, facecolor=light, alpha=0.35)
        handles.append((band, f"Random directions, 99th percentile ({limit:.3f})"))
        accuracy = probe[f"{matcher}_FIT_to_TUNE"]["raw"]["balanced_accuracy"]["point"]
        legend = ax.legend([h for h, _ in handles], [text for _, text in handles], loc="upper left",
                           fontsize=6.6, frameon=True, framealpha=0.95, edgecolor="#D9D9D9",
                           title=f"{matcher}  ·  side probe {accuracy:.2f}", title_fontsize=7,
                           borderpad=0.6, handletextpad=0.5)
        legend._legend_box.align = "left"
        legend.get_frame().set_linewidth(0.5)
        ax.set_ylabel("Change from the raw matcher")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(True)
        ax.tick_params(direction="out", length=3, width=0.6)

    # Leopards: full erasure only, with their own side direction; saved points and intervals.
    ax = axes[0]
    for metric, label, slot in SERIES:
        saved = leopard["difference_from_reference"]["erased"][metric]
        color = shade(metric, LIGHT_BLUE, BLUE)
        x = 1.25 + offsets[slot]
        low, high = saved["interval_95"]
        ax.errorbar(x, saved["point"], yerr=[[saved["point"] - low], [high - saved["point"]]], fmt="none",
                    ecolor=color, elinewidth=0.9, capsize=2.2, capthick=0.9, zorder=4)
        ax.scatter(x, saved["point"], marker="D", s=20, zorder=5, color=color,
                   edgecolors=[darker(color)], linewidths=0.8)
    ax.axvline(1.13, color="black", lw=0.4, linestyle=":")
    ax.text(1.25, -0.2, "Leopards\nown direction", ha="center", va="bottom", fontsize=6.5)
    axes[1].set_xticks((0, 0.25, 0.5, 0.75, 1.0), ("0", "0.25", "0.5", "0.75", "1"))
    axes[1].set_xlabel("Erasure strength")
    axes[0].set(xlim=(-0.08, 1.34), ylim=(-0.215, 0.215), yticks=(-0.2, -0.1, 0, 0.1, 0.2))
    axes[1].set(ylim=(-0.0125, 0.0125), yticks=(-0.01, -0.005, 0, 0.005, 0.01))
    axes[1].text(0.99, 0.04, "y axis enlarged 17×", transform=axes[1].transAxes, ha="right",
                 va="bottom", fontsize=6.5, color=GREEN)
    return fig


CATEGORIES = (("SAME_FLANK", "Same flank", GREEN), ("OPPOSITE_FLANK", "Opposite flank", LIGHT_GREEN),
              ("LIMITED", "Limited view", LIGHT_BLUE))


def signed(value):
    return f"{100 * value:+.1f}".replace("-", "−")


def figure5(q8, development_erasure, holdout):
    records = (
        ("Development folds", None),
        ("Flank-aware thresholds", q8["difference_from_raw"]["c1"]),
        ("Rank-parity adapter", q8["difference_from_raw"]["c2"]),
        ("Triplet-only adapter", q8["difference_from_raw"]["residual"]),
        ("Side-direction erasure", development_erasure["difference_from_raw"]["erasure"]),
        ("165 held-out lynx", None),
        ("Side-direction erasure", holdout["difference_from_raw"]["erasure"]),
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 4.0), sharey=True,
                                      gridspec_kw={"width_ratios": (2.6, 1), "wspace": 0.08})
    fig.subplots_adjust(left=0.22, right=0.97, top=0.92, bottom=0.13)
    height = 0.22
    y, ticks, labels = 0.0, [], []
    for label, data in records:
        if data is None:
            left.text(-39.5, y, label, ha="left", va="center", fontweight="bold")
            y += 0.7
            continue
        for offset, (group, _, color) in zip((-height, 0, height), CATEGORIES, strict=True):
            entry = data[group]["fmr"]
            low, high = (100 * value for value in entry["interval_95"])
            left.barh(y + offset, 100 * entry["point"], height=height * 0.92, color=color, lw=0)
            left.hlines(y + offset, low, high, color="black", lw=0.5)
        overall = data["overall"]["fmr"]
        low, high = (100 * value for value in overall["interval_95"])
        lowered = high < 0
        right.barh(y, 100 * overall["point"], height=0.5, color=BLUE if lowered else LIGHT_BLUE, lw=0)
        right.hlines(y, low, high, color="black", lw=0.6)
        right.text(min(low, 100 * overall["point"]) - 0.25, y,
                   f"{signed(overall['point'])} [{signed(overall['interval_95'][0])}, "
                   f"{signed(overall['interval_95'][1])}]", ha="right", va="center", fontsize=6.3,
                   fontweight="bold" if lowered else "normal")
        ticks.append(y)
        labels.append(label)
        y += 1
    left.set_yticks(ticks, labels)
    left.set_ylim(y - 0.45, -1.0)
    left.tick_params(axis="y", length=0)
    left.set_xlim(-40, 25)
    right.set_xlim(-9, 2.5)
    for axis in (left, right):
        axis.axvline(0, color="black", lw=0.6)
        axis.tick_params(axis="x", length=3, width=0.6)
    right.spines["left"].set_visible(False)
    right.tick_params(axis="y", length=0)
    left.set_xlabel("Change in false-merge rate by pair category (percentage points)")
    right.set_xlabel("Change overall (pp)")
    left.set_title("By pair category: errors move", loc="left", fontsize=7.5, pad=6)
    right.set_title("Overall: errors removed", loc="left", fontsize=7.5, pad=6)
    handles = [Rectangle((0, 0), 1, 1, color=color) for _, _, color in CATEGORIES]
    left.legend(handles, [name for _, name, _ in CATEGORIES], loc="upper left", ncol=3,
                frameon=False, fontsize=6.5, handlelength=1.2, columnspacing=1.2,
                bbox_to_anchor=(0, 1.0))
    left.set_ylim(y - 0.45, -1.6)
    return fig


def figure_s1(law):
    rows = {**law["discovery"], **law["test"]}
    listed = [key for _, members in LAW_GROUPS for key, _ in members]
    if sorted(listed) != sorted(rows):
        raise ValueError(f"Law rows not placed: {sorted(set(rows) ^ set(listed))}")
    columns = ((BONUS, "Flank\nbonus"), (IDENTITY, "Cross-flank\nidentity"), (PHI, "Observed Φ"),
               ("phi_predicted", "Predicted Φ"), ("error", "Law error"))
    error_norm = TwoSlopeNorm(vmin=-0.025, vcenter=0, vmax=0.025)
    layout, y = [], 0.0
    for group, members in LAW_GROUPS:
        layout.append((y, group, None))
        y += 1
        for key, label in members:
            layout.append((y, label, key))
            y += 1
    fig, ax = plt.subplots(figsize=(7.2, 7.0))
    fig.subplots_adjust(left=0.30, right=0.90, top=0.95, bottom=0.03)
    for column, (_, title) in enumerate(columns):
        ax.text(column + 0.5, -0.25, title, ha="center", va="bottom", fontweight="bold", fontsize=7)
    for y, label, key in layout:
        if key is None:
            ax.text(-0.15, y + 0.6, label, ha="right", va="center", fontweight="bold")
            continue
        ax.text(-0.15, y + 0.5, label, ha="right", va="center")
        if key in law["discovery"]:
            ax.plot(-0.07, y + 0.5, marker="o", markersize=2.6, color=BLUE, clip_on=False)
        for column, (metric, _) in enumerate(columns):
            value = rows[key][metric]
            if metric == "error":
                level, shade = error_norm(value), DIVERGING(error_norm(value))
                text = f"{value:+.3f}".replace("-", "−")
                dark = abs(level - 0.5) > 0.38
            else:
                level = PROBABILITY_NORM(value)
                shade, text, dark = GREEN_TO_BLUE(level), f"{value:.3f}", level > 0.85 or level < 0.1
            ax.add_patch(Rectangle((column, y), 1, 1, facecolor=shade, edgecolor="black", linewidth=0.35))
            ax.text(column + 0.5, y + 0.5, text, ha="center", va="center", fontsize=6.6,
                    color="white" if dark else "black")
    ax.set(xlim=(0, 5), ylim=(y + 1.0, -1.4))
    ax.set_axis_off()

    for left, cmap, norm, ticks, title in (
            (0.915, GREEN_TO_BLUE, PROBABILITY_NORM, (0.4, 0.5, 0.6, 0.7, 0.8, 0.9), "Rank\nprobability"),
            (0.915, DIVERGING, error_norm, (-0.02, 0, 0.02), "Law error")):
        bottom = 0.58 if title.startswith("Rank") else 0.25
        bar = fig.add_axes([left, bottom, 0.014, 0.25])
        values = np.linspace(norm.vmin, norm.vmax, 256)[:, None]
        bar.imshow(values, aspect="auto", cmap=cmap, norm=norm, origin="lower",
                   extent=(0, 1, norm.vmin, norm.vmax))
        bar.set_xticks([])
        bar.yaxis.tick_right()
        bar.set_yticks(ticks)
        bar.tick_params(labelsize=6, length=2, pad=1)
        for spine in bar.spines.values():
            spine.set_visible(False)
        bar.set_title(title, fontsize=6.5, loc="left", pad=4)
    fig.text(0.905, 0.12, "●  discovery\n    condition", fontsize=6, va="top", color=BLUE)
    return fig


def enrichment_settings(retrieval, catalogue):
    """(label, (expected, raw errors, erased errors)) for each setting and development set, from saved results."""
    def catalogue_entry(role, method, key):
        entry = catalogue[role]
        return {"point": entry["point"][method][key], "interval_95": entry["interval_95"][method][key]}

    settings = []
    for role, split, _ in SPLITS:
        methods = retrieval[role]["methods"]
        settings.append((f"Ranked retrieval\n{split}", (methods["raw"]["same_flank_base_share"],
                                                       methods["raw"]["same_flank_intrusion"],
                                                       methods["erased"]["same_flank_intrusion"])))
    for role, split, _ in SPLITS:
        settings.append((f"Automated catalogue\n{split}", (
            catalogue_entry(role, "raw", "same_flank_share_of_strangers"),
            catalogue_entry(role, "raw", "same_flank_share_of_false_merges"),
            catalogue_entry(role, "erased", "same_flank_share_of_false_merges"))))
    return settings


S2_BARS = ((LIGHT_GREEN, "Among all strangers"), (GREEN, "Among errors, raw matcher"),
           (BLUE, "Among errors, side direction erased"))


def figure_s2(retrieval, catalogue):
    """Same-flank strangers among all strangers and among errors, as 100% stacked columns."""
    settings = enrichment_settings(retrieval, catalogue)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.86, bottom=0.16)
    width, step = 0.8, 1.0
    positions, labels = [], []
    x = 0.0
    for group, (label, entries) in enumerate(settings):
        for column, (entry, (color, _)) in enumerate(zip(entries, S2_BARS, strict=True)):
            share = 100 * entry["point"]
            ax.bar(x, share, width=width, color=color, lw=0, zorder=2)
            ax.bar(x, 100 - share, bottom=share, width=width, color=color, alpha=0.18, lw=0, zorder=2)
            low, high = (100 * value for value in entry["interval_95"])
            ax.errorbar(x + width * 0.32, share, yerr=[[share - low], [high - share]], fmt="none",
                        ecolor=darker(color), elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=3)
            ax.text(x - width * 0.12, share + 1.5 if share < 20 else share - 2, f"{share:.0f}%", ha="center",
                    va="bottom" if share < 20 else "top", fontsize=6.4,
                    color="white" if share >= 20 and color != LIGHT_GREEN else "black", zorder=3)
            positions.append(x)
            labels.append(("All", "Raw", "Erased")[column])
            x += step
        ax.text(x - 2 * step, -13, label, ha="center", va="top", fontsize=7, transform=ax.transData)
        ax.text(x - 2.5 * step, 103, f"×{entries[1]['point'] / entries[0]['point']:.1f}", ha="center",
                fontsize=7, color=GREEN, fontweight="bold")
        x += 0.6
    ax.set_xticks(positions, labels, fontsize=6.4)
    ax.tick_params(axis="x", length=0)
    ax.set(ylim=(0, 110), yticks=(0, 25, 50, 75, 100), ylabel="Share of strangers or errors (%)")
    ax.spines["bottom"].set_visible(False)
    handles = [Rectangle((0, 0), 1, 1, color=color) for color, _ in S2_BARS]
    ax.legend(handles, ["Same-flank strangers among all strangers", "… among errors, raw matcher",
                        "… among errors, side direction erased"], loc="lower center", bbox_to_anchor=(0.5, 1.02),
              ncol=3, frameon=False, fontsize=6.6, handlelength=1.2, columnspacing=1.2)
    return fig


PHOTO_ROOT = ROOT / "local_data/czechlynx"
# CzechLynx (CC BY 4.0) development images with a human side label: lynx_176 as the anchor animal, lynx_240 as the stranger.
# Photo set chosen by the author: lynx_317 as the anchor animal, lynx_100 as the stranger.
PHOTOS = {"anchor": "12640_lynx_317", "SS": "08011_lynx_317", "SO": "10279_lynx_317",
          "DS": "37638_lynx_100", "DO": "37915_lynx_100"}
CELL_COLORS = {"SS": BLUE, "SO": LIGHT_BLUE, "DS": GREEN, "DO": LIGHT_GREEN}


def lynx_photo(image_name, rows):
    """A square colour crop around the image's segmentation mask."""
    from PIL import Image
    from pferi.mask_qa.qa import decode_mask

    row = rows[image_name]
    image = Image.open(PHOTO_ROOT / row["path"]).convert("RGB")
    ys, xs = np.nonzero(decode_mask(row["mask"]))
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    half = 0.56 * max(xs.max() - xs.min(), ys.max() - ys.min())
    return image.crop((cx - half, cy - half, cx + half, cy + half)).resize((400, 400))


def kde(values, grid, bandwidth=0.025):
    density = np.exp(-0.5 * ((grid[:, None] - values[None, :]) / bandwidth) ** 2).sum(axis=1)
    return density / density.max()


def figure1(scores_by_role, decomposition, photos):
    import csv
    from matplotlib.lines import Line2D
    from matplotlib.patches import Ellipse, FancyArrowPatch
    from pferi import side_estimator

    labels = report("pair_scoring/plan", M2)["images"]
    rows = {}
    with open(PHOTO_ROOT / "czechlynx_real.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            rows[row["path"].rsplit("/", 1)[-1].rsplit(".", 1)[0]] = row
    side_labels = load_json(ROOT / "local_data/annotations/image_attributes/private/collected/labels.json")[
        "labels"]
    anchor, stranger = labels[photos["anchor"]]["identity"], labels[photos["DS"]]["identity"]
    expected = {"anchor": (anchor, "LEFT"), "SS": (anchor, "LEFT"), "SO": (anchor, "RIGHT"),
                "DS": (stranger, "LEFT"), "DO": (stranger, "RIGHT")}
    if anchor == stranger or len(set(photos.values())) != len(photos):
        raise ValueError("Figure 1 needs two different lynx and five different photographs")
    for role, image in photos.items():
        identity, side = expected[role]
        if labels[image]["identity"] != identity or side_labels[image]["side"] != side:
            raise ValueError(f"{image} is not {identity} {side}")
        # The facing direction a reader sees must agree with the labelled flank.
        if side_estimator.pose_side(side_estimator.parse_pose(rows[image]["pose"])) != side:
            raise ValueError(f"{image}: skeleton facing direction disagrees with the {side} label")

    fig = plt.figure(figsize=(7.2, 3.3))

    # a. The identity-by-flank design around one anchor photograph.
    size_w, size_h = 0.105, 0.105 * 7.2 / 3.3
    boxes = {"anchor": (0.025, 0.355), "SS": (0.215, 0.60), "SO": (0.345, 0.60),
             "DS": (0.215, 0.11), "DO": (0.345, 0.11)}
    # Line ends (figure coordinates) chosen so that no line crosses another photograph.
    ends = {"SS": ((0.13, 0.52), (0.215, 0.70)), "SO": ((0.13, 0.48), (0.345, 0.605)),
            "DS": ((0.13, 0.40), (0.215, 0.22)), "DO": ((0.13, 0.44), (0.345, 0.333))}
    for role, (x, y) in boxes.items():
        ax = fig.add_axes([x, y, size_w, size_h])
        ax.imshow(lynx_photo(photos[role], rows))
        ax.set_xticks([])
        ax.set_yticks([])
        color = "black" if role == "anchor" else CELL_COLORS[role]
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(color)
            spine.set_linewidth(1.6 if role != "anchor" else 0.8)
        if role == "anchor":
            ax.set_title("Lynx A, left flank", fontsize=7, pad=3)
            continue
        (x0, y0), (x1, y1) = ends[role]
        fig.add_artist(Line2D([x0, x1], [y0, y1], color=CELL_COLORS[role], lw=1.6, transform=fig.transFigure,
                              zorder=0))
        ax.text(0.04, 0.96, role, transform=ax.transAxes, ha="left", va="top", fontsize=7, fontweight="bold",
                color="white", bbox={"boxstyle": "square,pad=0.25", "facecolor": CELL_COLORS[role], "lw": 0})
    fig.text(0.215 + size_w / 2, 0.93, "Same flank", ha="center", fontsize=7, fontweight="bold")
    fig.text(0.345 + size_w / 2, 0.93, "Opposite flank", ha="center", fontsize=7, fontweight="bold")
    fig.text(0.468, 0.60 + size_h / 2, "Same lynx", rotation=270, va="center", fontsize=7, fontweight="bold")
    fig.text(0.468, 0.11 + size_h / 2, "Different lynx", rotation=270, va="center", fontsize=7,
             fontweight="bold")

    # b. The three rank quantities, drawn from the saved D1 scores.
    cells = dict(zip(CELLS, scores_by_role["FIT"], strict=True))
    rank = decomposition["primary_FIT"]["rank"]
    grid = np.linspace(-0.05, 0.65, 300)
    comparisons = (("DS", "DO", BONUS, "Flank bonus"), ("SO", "DO", IDENTITY, "Cross-flank identity"),
                   ("SO", "DS", PHI, "Cross-flank matching Φ"))
    for index, (high, low, metric, title) in enumerate(comparisons):
        ax = fig.add_axes([0.515, 0.68 - index * 0.235, 0.225, 0.15])
        for cell in (low, high):
            ax.fill_between(grid, kde(cells[cell], grid), color=CELL_COLORS[cell], alpha=0.75, lw=0)
            ax.plot(grid, kde(cells[cell], grid), color=CELL_COLORS[cell], lw=0.8)
        ax.set_title(f"{title}   P({high} > {low}) = {rank[metric]['point']:.2f}", fontsize=6.8, loc="left",
                     pad=2)
        ax.text(0.98, 0.78, high, color=CELL_COLORS[high], transform=ax.transAxes, ha="right", fontsize=6.5,
                fontweight="bold")
        ax.text(0.98, 0.50, low, color=CELL_COLORS[low], transform=ax.transAxes, ha="right", fontsize=6.5,
                fontweight="bold")
        ax.set(xlim=(-0.05, 0.65), ylim=(0, 1.08), yticks=[])
        ax.spines["left"].set_visible(False)
        ax.tick_params(labelsize=6, length=2, pad=1)
        if index < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Cosine score, D1", fontsize=6.5, labelpad=1)
    fig.text(0.627, 0.035, "SO − DS  =  (SO − DO)  −  (DS − DO)", ha="center", fontsize=7, fontweight="bold")

    # c. Schematic: the side direction and its erasure.
    ax = fig.add_axes([0.79, 0.08, 0.2, 0.82])
    ax.set_axis_off()
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.text(0.5, 0.97, "Embedding (schematic)", ha="center", va="top", fontsize=7)
    for x, color, label in ((0.27, LIGHT_GREEN, "left\nflanks"), (0.73, LIGHT_BLUE, "right\nflanks")):
        ax.add_patch(Ellipse((x, 0.72), 0.34, 0.22, color=color, alpha=0.8, lw=0))
        ax.text(x, 0.72, label, ha="center", va="center", fontsize=6.3)
    ax.add_patch(FancyArrowPatch((0.12, 0.555), (0.88, 0.555), arrowstyle="-|>", mutation_scale=8, lw=0.9,
                                 color=BLUE))
    ax.text(0.5, 0.515, "side direction u", ha="center", va="top", fontsize=6.5, color=BLUE)
    ax.add_patch(FancyArrowPatch((0.5, 0.45), (0.5, 0.33), arrowstyle="-|>", mutation_scale=8, lw=0.9,
                                 color="black"))
    ax.text(0.53, 0.39, "x − (x·u) u", ha="left", va="center", fontsize=6.5)
    ax.add_patch(Ellipse((0.47, 0.17), 0.34, 0.22, color=LIGHT_GREEN, alpha=0.75, lw=0))
    ax.add_patch(Ellipse((0.53, 0.17), 0.34, 0.22, color=LIGHT_BLUE, alpha=0.75, lw=0))
    ax.text(0.5, 0.02, "side erased: flanks overlap", ha="center", va="bottom", fontsize=6.5)
    return fig


def main():
    try:
        findfont(FontProperties(family="Arial"), fallback_to_default=False)
        font = "Arial"
    except ValueError:
        findfont(FontProperties(family="Helvetica"), fallback_to_default=False)
        font = "Helvetica"
    plt.rcParams.update({
        "font.family": font, "font.size": 7.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "figure.facecolor": "white",
        "axes.edgecolor": "black", "xtick.direction": "out", "ytick.direction": "out",
        "savefig.facecolor": "white",
    })
    decomposition = report("decomposition")["analyses"]
    erasure = report("erasure")["analyses"]
    leopard = report("side_axis")["part_a"]["own_species_cross_fitted_leopard"]["contrasts"]
    law = report("law")["rows"]
    cells = saved_score_cells(decomposition)
    figures = (
        ("1", figure1(cells, decomposition, PHOTOS)),
        ("S1", figure_s1(law)),
        ("S2", figure_s2(report("retrieval")["roles"], report("catalogue")["roles"])),
        ("2", figure2(cells, decomposition)),
        ("3", figure3(law)),
        ("4", figure4(report("probe")["analyses"], erasure, leopard)),
        ("5", figure5(report("q8/report", M2)["decision_endpoint"],
                      report("q8/erasure", M2)["decision_endpoint"], report("holdout_erasure")["decision_endpoint"])),
    )
    for number, fig in figures:
        for suffix in ("pdf", "png"):
            fig.savefig(FLANK / f"figure{number}.{suffix}", dpi=300)
        plt.close(fig)
        print(f"Wrote outputs/m2/flank_shortcut/figure{number}.pdf and .png")


if __name__ == "__main__":
    main()

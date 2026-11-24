"""Stage B catalogue simulation on the dated FIT and TUNE encounter representatives."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, datetime
from fractions import Fraction
from random import Random
from statistics import mean
from typing import Iterable, NamedTuple

import numpy as np

from pferi.data.core import image_id


CONFIG = {
    "roles": ["FIT", "TUNE"],
    "minimum_flank_yes_probability": 0.5,
    "first_year_days": 365,
    "turning_probabilities": [step / 10 for step in range(9)],
    "seed": 20261112,
    "replicates": 200,
    "interval_percentiles": [2.5, 97.5],
}

LEFT, RIGHT = 1, 2
BOTH = LEFT | RIGHT


class Encounter(NamedTuple):
    date: date
    encounter_id: str
    flank: int


def prepare_encounters(
    plan: dict, csv_rows: Iterable[dict], predictions: dict, fit_out_of_fold: dict,
) -> tuple[dict[str, list[Encounter]], dict]:
    """Keep one dated representative per development identity and encounter."""
    selected = {}
    exclusions = dict.fromkeys(("holdout_image_rows", "undated_representatives"), 0)
    for image, row in plan["images"].items():
        role = row["role"]
        if role == "HOLDOUT":
            exclusions["holdout_image_rows"] += 1
        elif role not in CONFIG["roles"]:
            raise ValueError(f"unexpected plan role {role!r} for {image}")
        elif row["representative"]:
            selected[image] = row

    dates = {}
    for row in csv_rows:
        image = image_id(row["path"])
        if image in selected:
            value = row["date"].strip()
            if image in dates and dates[image] != value:
                raise ValueError(f"conflicting dates for representative {image}")
            dates[image] = value

    sources = {
        "FIT": {row["image_id"]: row for row in fit_out_of_fold["predictions"]
                if row["image_id"] in selected and selected[row["image_id"]]["role"] == "FIT"},
        "TUNE": {row["image_id"]: row for row in predictions["predictions"]
                 if row["image_id"] in selected and selected[row["image_id"]]["role"] == "TUNE"},
    }
    histories = defaultdict(list)
    seen_encounters = set()
    for image, row in selected.items():
        if image not in dates:
            raise ValueError(f"provider CSV has no row for representative {image}")
        if not dates[image]:
            exclusions["undated_representatives"] += 1
            continue
        try:
            sighting_date = datetime.strptime(dates[image], "%d-%m-%Y").date()
        except ValueError as exc:
            raise ValueError(f"invalid date {dates[image]!r} for representative {image}") from exc
        role = row["role"]
        if image not in sources[role]:
            raise ValueError(f"missing {role} prediction for representative {image}")
        prediction = sources[role][image]
        probabilities = prediction["side_probabilities"]
        side = max(probabilities, key=probabilities.__getitem__)
        flank = (
            {"LEFT": LEFT, "RIGHT": RIGHT}.get(side, 0)
            if prediction["flank_yes_probability"] >= CONFIG["minimum_flank_yes_probability"]
            else 0
        )
        identity, encounter = row["identity"], row["encounter"]
        if (identity, encounter) in seen_encounters:
            raise ValueError(f"multiple dated representatives for {identity}, encounter {encounter}")
        seen_encounters.add((identity, encounter))
        histories[identity].append(Encounter(sighting_date, encounter, flank))
    return {identity: sorted(histories[identity]) for identity in sorted(histories)}, exclusions


def _kaplan_meier_quantiles(observations: list[tuple[int, bool]]) -> tuple[int | None, int | None]:
    events = Counter(day for day, completed in observations if completed)
    exits = Counter(day for day, _ in observations)
    at_risk = len(observations)
    survival = Fraction(1)
    median = upper_quartile = None
    for day in sorted(exits):
        # Same-day censoring happens after the completion events.
        if events[day]:
            survival *= Fraction(at_risk - events[day], at_risk)
        if median is None and survival <= 0.5:
            median = day
        if survival <= 0.25:
            upper_quartile = day
            break
        at_risk -= exits[day]
    return median, upper_quartile


def catalogue_metrics(
    histories: dict[str, list[Encounter]], p: float = 0, *, seed: int = CONFIG["seed"],
    s1_accuracy: float = 1.0,
) -> dict:
    """Measure one catalogue trajectory with an optional extra flank per readable encounter."""
    rng = Random(seed)
    readable_resightings = opposite_only = completed_within_year = 0
    observations = []
    for encounters in histories.values():
        catalogue = 0
        completed = False
        first_date = encounters[0].date
        for index, encounter in enumerate(encounters):
            day = (encounter.date - first_date).days
            flank = encounter.flank
            if flank and index and day <= CONFIG["first_year_days"]:
                readable_resightings += 1
                opposite_only += catalogue == (BOTH ^ flank)
            if flank:
                catalogue |= flank
                if p:
                    # Share draws across probabilities and sensitivity runs.
                    turn, correct = rng.random(), rng.random()
                    if turn < p and correct < s1_accuracy:
                        catalogue = BOTH
            if catalogue == BOTH and not completed:
                completed = True
                observations.append((day, True))
                completed_within_year += day <= CONFIG["first_year_days"]
        if not completed:
            observations.append((day, False))

    median, upper_quartile = _kaplan_meier_quantiles(observations)
    identities = len(histories)
    return {
        "first_year_opposite_flank_only_share": opposite_only / readable_resightings if readable_resightings else None,
        "kaplan_meier_median_days": median,
        "kaplan_meier_75th_percentile_days": upper_quartile,
        "completed_share": sum(completed for _, completed in observations) / identities if identities else None,
        "completed_within_365_days_share": completed_within_year / identities if identities else None,
    }


def _summarize(replicates: list[dict]) -> dict:
    summary = {}
    for metric in replicates[0]:
        values = [run[metric] for run in replicates if run[metric] is not None]
        summary[metric] = {
            "mean": mean(values) if values else None,
            "interval_95": np.percentile(values, CONFIG["interval_percentiles"]).tolist() if values else None,
            "defined_replicates": len(values),
        }
    return summary


def build_report(
    plan: dict, csv_rows: Iterable[dict], predictions: dict, fit_out_of_fold: dict, side_report: dict,
) -> dict:
    histories, exclusions = prepare_encounters(plan, csv_rows, predictions, fit_out_of_fold)
    accuracy = side_report["test"]["lateral"]["accuracy"]
    if not 0 <= accuracy <= 1:
        raise ValueError("S1 TUNE lateral accuracy must be in [0, 1]")
    baseline = catalogue_metrics(histories)
    rng = Random(CONFIG["seed"])
    seeds = [rng.getrandbits(64) for _ in range(CONFIG["replicates"])]
    scenarios = []
    for p in CONFIG["turning_probabilities"]:
        scenarios.append({
            "turning_probability": p,
            **{
                name: _summarize([
                    catalogue_metrics(histories, p, seed=seed, s1_accuracy=s1_accuracy) if p else baseline
                    for seed in seeds
                ])
                for name, s1_accuracy in (("scenario", 1.0), ("s1_error_sensitivity", accuracy))
            },
        })
    return {
        "cohort": {
            "identities": len(histories),
            "dated_encounter_representatives": sum(map(len, histories.values())),
            **exclusions,
        },
        "s1_tune_lateral_accuracy": accuracy,
        "s1_error_probability": 1 - accuracy,
        "baseline": baseline,
        "scenarios": scenarios,
        "summary_method": (
            "Kaplan-Meier quantiles use the first day survival reaches 0.5 or 0.25 "
            "and are null if that threshold is never reached. Unfinished identities are censored "
            "at their last dated encounter. Monte Carlo summaries use the defined replicates only."
        ),
    }

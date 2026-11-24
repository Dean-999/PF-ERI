from datetime import date, timedelta

import pytest

from pferi.two_flank_simulation import (
    CONFIG,
    LEFT,
    RIGHT,
    Encounter,
    build_report,
    catalogue_metrics,
)

START = date(2020, 1, 1)


def history(*sightings):
    return [Encounter(START + timedelta(days=day), str(index), flank)
            for index, (day, flank) in enumerate(sightings)]


def prediction(image, side, flank_yes_probability=0.5):
    return {
        "image_id": image,
        "side_probabilities": {"LEFT": 0.1, "RIGHT": 0.1, "FRONT": 0.1, side: 0.8},
        "flank_yes_probability": flank_yes_probability,
    }


@pytest.fixture
def scenario_inputs():
    entries = {
        "fit_first": ("FIT", "lynx_a", "1", True, "01-01-2020"),
        "fit_next": ("FIT", "lynx_a", "2", True, "02-01-2020"),
        "fit_undated": ("FIT", "lynx_a", "3", True, ""),
        "fit_nonrep": ("FIT", "lynx_a", "1", False, "31-12-2019"),
        "tune_front": ("TUNE", "lynx_b", "1", True, "01-01-2020"),
        "tune_unreadable": ("TUNE", "lynx_b", "2", True, "02-01-2020"),
        "holdout": ("HOLDOUT", "lynx_a", "4", True, "00-00-0000"),
        "holdout_nonrep": ("HOLDOUT", "lynx_a", "4", False, "00-00-0000"),
    }
    plan = {"images": {
        image: {"role": role, "identity": identity, "encounter": encounter, "representative": representative}
        for image, (role, identity, encounter, representative, _) in entries.items()
    }}
    rows = [{"path": f"images/{image}.jpg", "date": entry[-1]} for image, entry in entries.items()]
    adopted = {"predictions": [
        prediction("fit_first", "RIGHT"),
        prediction("fit_next", "RIGHT"),
        prediction("tune_front", "FRONT"),
        prediction("tune_unreadable", "LEFT", 0.49),
    ]}
    out_of_fold = {"predictions": [prediction("fit_first", "LEFT"), prediction("fit_next", "RIGHT")]}
    side_report = {"test": {"lateral": {"accuracy": 0.0}}}
    return plan, rows, adopted, out_of_fold, side_report


def test_baseline_uses_only_dated_development_representatives(scenario_inputs):
    report = build_report(*scenario_inputs)

    assert report["cohort"] == {
        "identities": 2,
        "dated_encounter_representatives": 4,
        "holdout_image_rows": 2,
        "undated_representatives": 1,
    }
    baseline = report["baseline"]
    assert baseline == {
        "first_year_opposite_flank_only_share": 1.0,
        "kaplan_meier_median_days": 1,
        "kaplan_meier_75th_percentile_days": None,
        "completed_share": 0.5,
        "completed_within_365_days_share": 0.5,
    }
    zero = report["scenarios"][0]
    assert zero["turning_probability"] == 0
    for metric, expected in baseline.items():
        assert zero["scenario"][metric] == {
            "mean": expected,
            "interval_95": [expected, expected] if expected is not None else None,
            "defined_replicates": CONFIG["replicates"] if expected is not None else 0,
        }
    assert zero["s1_error_sensitivity"] == zero["scenario"]


def test_turning_at_every_readable_encounter():
    histories = {
        "a": history((0, LEFT), (10, RIGHT)),
        "b": history((0, 0), (10, RIGHT), (15, LEFT)),
        "c": history((0, 0), (25, 0)),
    }

    result = catalogue_metrics(histories, 1)

    assert result["first_year_opposite_flank_only_share"] == 0
    assert result["kaplan_meier_median_days"] == 10
    assert result["completed_share"] == pytest.approx(2 / 3)
    assert catalogue_metrics({"a": history((0, LEFT))}, 1)["kaplan_meier_median_days"] == 0
    assert catalogue_metrics(histories, 1, s1_accuracy=0) == catalogue_metrics(histories)


def test_first_year_counts_only_readable_resightings_before_updates():
    result = catalogue_metrics({
        "a": history((0, LEFT), (1, LEFT), (2, 0), (365, RIGHT), (366, RIGHT)),
        "b": history((0, 0), (3, LEFT), (366, RIGHT)),
    })

    assert result["first_year_opposite_flank_only_share"] == pytest.approx(1 / 3)
    assert result["completed_within_365_days_share"] == 0.5
    assert result["completed_share"] == 1
    assert result["kaplan_meier_median_days"] == 365
    assert result["kaplan_meier_75th_percentile_days"] == 366


def test_kaplan_meier_uses_censoring_and_keeps_same_day_censors_at_risk():
    histories = {
        "early_censor": history((0, LEFT)),
        "same_day_censor": history((0, LEFT), (10, LEFT)),
        "early_completion": history((0, LEFT), (10, RIGHT)),
        "late_completion": history((0, LEFT), (20, RIGHT)),
    }
    result = catalogue_metrics(histories)

    assert result["completed_share"] == 0.5
    assert result["kaplan_meier_median_days"] == 20
    assert result["kaplan_meier_75th_percentile_days"] == 20
    histories["late_completion"] = history((0, LEFT), (20, LEFT))

    result = catalogue_metrics(histories)
    assert result["kaplan_meier_median_days"] is None
    assert result["kaplan_meier_75th_percentile_days"] is None


def test_chronology_breaks_date_ties_by_encounter_id(scenario_inputs):
    plan, rows, adopted, out_of_fold, side_report = scenario_inputs
    plan["images"]["fit_same_day"] = {
        "role": "FIT", "identity": "lynx_a", "encounter": "3", "representative": True,
    }
    rows.insert(0, {"path": "images/fit_same_day.jpg", "date": "01-01-2020"})
    out_of_fold["predictions"].append(prediction("fit_same_day", "RIGHT"))
    # If encounter 3 comes first, its readable flank is absent from the re-sighting denominator.
    out_of_fold["predictions"][0] = prediction("fit_first", "FRONT")
    out_of_fold["predictions"][1] = prediction("fit_next", "LEFT")
    plan["images"] = dict(reversed(list(plan["images"].items())))

    baseline = build_report(plan, rows, adopted, out_of_fold, side_report)["baseline"]

    assert baseline["first_year_opposite_flank_only_share"] == 0.5
    assert baseline["kaplan_meier_median_days"] == 1


def test_seeded_report_is_reproducible_and_sensitivity_removes_false_additions(scenario_inputs):
    report = build_report(*scenario_inputs)

    assert report == build_report(*scenario_inputs)
    assert [row["turning_probability"] for row in report["scenarios"]] == [i / 10 for i in range(9)]
    metric = "first_year_opposite_flank_only_share"
    for scenario in report["scenarios"][1:]:
        assert 0 < scenario["scenario"][metric]["mean"] < 1
        assert scenario["s1_error_sensitivity"][metric]["mean"] == 1


def test_dated_fit_image_never_falls_back_to_adopted_prediction(scenario_inputs):
    plan, rows, adopted, out_of_fold, side_report = scenario_inputs
    out_of_fold["predictions"].pop(0)

    with pytest.raises(ValueError, match="missing FIT prediction for representative fit_first"):
        build_report(plan, rows, adopted, out_of_fold, side_report)

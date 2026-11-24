import numpy as np
import pytest
from PIL import Image

from pferi.leopard_replication import build_pairs, crop_box, lateral_annotations, score_and_summarise


def coco(annotations):
    images = [{"id": index, "file_name": f"{index}.jpg"} for index in range(20)]
    return {"images": images, "annotations": [
        {"id": index, "image_id": image, "bbox": [0, 0, 10, 10], "name": name, "viewpoint": viewpoint}
        for index, (image, name, viewpoint) in enumerate(annotations)]}


def test_only_named_left_and_right_annotations_are_lateral():
    records, counts = lateral_annotations(coco([(0, "a", "left"), (1, "a", "frontleft"), (2, "", "right"),
                                                (3, "b", "right"), (4, "b", "up")]))
    assert [(record["identity"], record["side"]) for record in records] == [("a", "LEFT"), ("b", "RIGHT")]
    assert counts["unnamed"] == 1
    assert counts["viewpoint_values"] == {"frontleft": 1, "left": 1, "right": 2, "up": 1}


def test_missing_identity_field_is_reported():
    with pytest.raises(ValueError, match="keys are"):
        lateral_annotations({"images": [], "annotations": [{"id": 1, "image_id": 0, "bbox": [0, 0, 1, 1]}]})


def test_pair_design_balances_classes_and_respects_sides():
    rows = [(0, "a", "left"), (1, "a", "right"), (2, "a", "right"), (3, "b", "left"), (4, "b", "right"),
            (5, "c", "left"), (6, "d", "right"), (7, "a", "left")]
    records, _ = lateral_annotations(coco(rows))
    pairs = build_pairs(records, seed=1)
    side = {record["annotation_id"]: record["side"] for record in records}
    same = [pair for pair in pairs if pair["pair_class"] == "SAME_IDENTITY"]
    different = [pair for pair in pairs if pair["pair_class"] == "DIFFERENT_IDENTITY"]
    assert len(same) == 5 and len(different) == 5  # a: 2 lefts x 2 rights, b: 1 x 1
    assert all(side[pair["image_a"]] != side[pair["image_b"]] for pair in same)
    assert all(side[pair["image_a"]] == side[pair["image_b"]] and pair["identity_a"] != pair["identity_b"]
               for pair in different)
    assert len({frozenset((pair["image_a"], pair["image_b"])) for pair in pairs}) == len(pairs)
    assert build_pairs(records, seed=1) == pairs


def test_one_sided_individuals_give_a_clear_error():
    records, _ = lateral_annotations(coco([(0, "a", "left"), (1, "b", "right")]))
    with pytest.raises(ValueError, match="both a LEFT and a RIGHT"):
        build_pairs(records)


def test_same_identity_pairs_are_capped():
    rows = [(index, "a", "left") for index in range(5)] + [(index + 5, "a", "right") for index in range(5)]
    rows += [(10, "b", "left"), (11, "c", "left"), (12, "b", "right"), (13, "c", "right")]
    records, _ = lateral_annotations(coco(rows))
    same = [pair for pair in build_pairs(records, cap=3) if pair["pair_class"] == "SAME_IDENTITY"]
    assert sum(pair["identity_a"] == "a" for pair in same) == 3


def test_crop_box_clips_to_image():
    image = Image.new("RGB", (20, 10))
    assert crop_box(image, [15.5, -3, 10, 8]).size == (5, 5)
    with pytest.raises(ValueError, match="empty box"):
        crop_box(image, [25, 0, 3, 3])


def test_scores_use_normalized_features_and_human_sides():
    plan = {
        "annotations": [{"annotation_id": "1", "side": "LEFT"}, {"annotation_id": "2", "side": "RIGHT"},
                        {"annotation_id": "3", "side": "LEFT"}],
        "pairs": [{"image_a": "1", "image_b": "2", "identity_a": "a", "identity_b": "a", "pair_class": "SAME_IDENTITY"},
                  {"image_a": "1", "image_b": "3", "identity_a": "a", "identity_b": "b",
                   "pair_class": "DIFFERENT_IDENTITY"}],
    }
    features = {"1": np.array([2.0, 0.0]), "2": np.array([3.0, 3.0]), "3": np.array([0.0, 5.0])}
    result = score_and_summarise(plan, features)
    assert result["point"] == 1.0  # cos 0.707 for the same animal beats cos 0 for the stranger
    assert result["cells"]["SAME_IDENTITY/OPPOSITE_FLANK"]["median_score"] == pytest.approx(2 ** -0.5)

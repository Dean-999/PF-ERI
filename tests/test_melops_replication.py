from pferi.melops_replication import eligible_records, melops_pairs, sheet_draw


def row(image, identity, side, date, tagged="1", tagloss="0", blurry="0"):
    return {"filename_year": image, "ID": identity, "side": side, "date": date, "tagged": tagged,
            "suspected_tagloss": tagloss, "blurry": blurry}


ROWS = [
    row("a1", "a", "left", "01.06.2020"), row("a2", "a", "right", "01.06.2020"),
    row("a3", "a", "right", "02.07.2021"), row("a4", "a", "left", "02.07.2021"),
    row("b1", "b", "left", "01.06.2020"), row("b2", "b", "right", "05.06.2020"),
    row("c1", "c", "left", "03.06.2020"), row("c2", "c", "right", "03.06.2020"),
    row("d1", "d", "right", "09.06.2020"),
    row("x1", "x", "left", "01.06.2020", tagged="0"), row("y1", "y", "left", "01.06.2020", blurry="1"),
    row("z1", "z", "left", "01.06.2020", tagloss="1"),
]


def test_untagged_blurry_and_tag_loss_images_are_excluded():
    assert {record["identity"] for record in eligible_records(ROWS)} == {"a", "b", "c", "d"}


def test_pairs_never_share_a_capture_date():
    records = eligible_records(ROWS)
    date = {record["annotation_id"]: record["date"] for record in records}
    side = {record["annotation_id"]: record["side"] for record in records}
    pairs = melops_pairs(records)
    same = [pair for pair in pairs if pair["pair_class"] == "SAME_IDENTITY" and side[pair["image_a"]] != side[pair["image_b"]]]
    assert {(pair["image_a"], pair["image_b"]) for pair in same} == {("a1", "a3"), ("a4", "a2"), ("b1", "b2")}
    assert all(date[pair["image_a"]] != date[pair["image_b"]] for pair in pairs)
    assert sum(pair["pair_class"] == "DIFFERENT_IDENTITY" for pair in pairs) == len(same)
    same_images = {image for pair in same for image in (pair["image_a"], pair["image_b"])}
    assert {image for pair in pairs for image in (pair["image_a"], pair["image_b"])} == same_images


def test_control_pairs_are_same_side_on_different_dates_within_the_planned_images():
    records = eligible_records(ROWS)
    side = {record["annotation_id"]: record["side"] for record in records}
    control = [pair for pair in melops_pairs(records)
               if pair["pair_class"] == "SAME_IDENTITY" and side[pair["image_a"]] == side[pair["image_b"]]]
    assert {(pair["image_a"], pair["image_b"]) for pair in control} == {("a1", "a4"), ("a2", "a3")}


def test_sheet_uses_individuals_with_both_sides_on_one_date():
    draw = sheet_draw(eligible_records(ROWS), count=12)
    assert sorted(draw) == [("a1", "a2"), ("c1", "c2")]

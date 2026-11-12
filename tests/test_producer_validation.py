import json
import random
import string

import pytest

from pferi.producer_validation import (
    TRANSPORT_POLICY_VERSION,
    VALIDATOR_VERSION,
    producer_output_schema,
    validate_producer_output,
)


def _scales():
    return [
        {
            "frame_width": 100, "frame_height": 80,
            "native_width": 50, "native_height": 40,
            "scale_x_native_per_frame_pixel": 0.5,
            "scale_y_native_per_frame_pixel": 0.5,
        },
        {
            "frame_width": 120, "frame_height": 90,
            "native_width": 60, "native_height": 45,
            "scale_x_native_per_frame_pixel": 0.5,
            "scale_y_native_per_frame_pixel": 0.5,
        },
    ]


def _image(*, visibility="YES", detail="YES", region=(10.5, 8.5, 70.5, 60.5)):
    return {
        "visibility": visibility,
        "detail": detail,
        "region_pixels": region,
        "torso_portion": "lateral torso",
        "detail_basis": "separate visible markings",
    }


def _payload():
    return {
        "a": _image(),
        "b": _image(region=(12.5, 9.5, 90.5, 70.5)),
        "same_side": "YES",
        "side_basis": "both show the same flank orientation",
        "common_extent": "YES",
        "extent_basis": "both include the shoulder-to-mid-torso segment",
    }


def _result(value):
    return validate_producer_output(json.dumps(value), _scales())


def test_producer_output_schema_matches_required_fields_and_value_contract():
    schema = producer_output_schema(_scales())
    properties = schema["properties"]

    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert set(properties) == set(_payload())
    assert set(schema["required"]) == set(_payload())
    assert schema["additionalProperties"] is False
    for field in ("same_side", "common_extent"):
        assert properties[field] == {"type": "string", "enum": ["NO", "UNKNOWN", "YES"]}
    for field in ("side_basis", "extent_basis"):
        assert properties[field] == {"type": "string", "minLength": 1}

    for side, width, height in (("a", 100, 80), ("b", 120, 90)):
        image = properties[side]
        image_properties = image["properties"]
        assert set(image_properties) == set(_image().keys())
        assert set(image["required"]) == set(_image())
        assert image["additionalProperties"] is False
        for field in ("visibility", "detail"):
            assert image_properties[field] == {
                "type": "string", "enum": ["NO", "UNKNOWN", "YES"],
            }
        for field in ("torso_portion", "detail_basis"):
            assert image_properties[field] == {"type": "string", "minLength": 1}

        region = image_properties["region_pixels"]["anyOf"]
        assert region[0] == {"type": "null"}
        assert region[1]["minItems"] == region[1]["maxItems"] == 4
        assert region[1]["prefixItems"] == [
            {"type": "number", "minimum": 0, "maximum": bound}
            for bound in (width, height, width, height)
        ]


def test_versions_and_bare_json_return_v1_mapped_prediction_without_mutating_text():
    raw = json.dumps(_payload(), separators=(",", ":"))
    before = raw
    result = validate_producer_output(raw, _scales())

    assert VALIDATOR_VERSION == "pferi.producer_validation.2"
    assert TRANSPORT_POLICY_VERSION == "pferi.producer_transport.2"
    assert result["valid"] is True
    assert result["transport"] == "BARE_JSON"
    assert result["errors"] == []
    assert result["protocol_review_flags"] == []
    assert result["prediction"]["a"]["region_pixels"] == [10.5, 8.5, 70.5, 60.5]
    assert result["prediction"]["a"]["region_native_pixels"] == [5.25, 4.25, 35.25, 30.25]
    assert raw == before


def test_one_complete_json_fence_is_accepted():
    raw = "  \n```json\n" + json.dumps(_payload()) + "\n```\t"
    result = validate_producer_output(raw, _scales())

    assert result["valid"] is True
    assert result["transport"] == "JSON_FENCE"
    assert result["errors"] == []


def test_crlf_json_fence_preserves_its_body(monkeypatch):
    from pferi import annotation_producer

    body = json.dumps(_payload(), indent=2).replace("\n", "\r\n")
    seen = []
    monkeypatch.setattr(annotation_producer, "_validate_prediction", lambda text, scales: seen.append(text) or {})
    result = validate_producer_output(f"```json\r\n{body}\r\n```", _scales())

    assert result["valid"] is True
    assert result["transport"] == "JSON_FENCE"
    assert seen == [body]


def test_fence_markers_inside_json_strings_are_preserved():
    value = _payload()
    value["a"]["detail_basis"] = "separate ``` visible markings"
    result = validate_producer_output("```json\n" + json.dumps(value) + "\n```", _scales())

    assert result["valid"] is True
    assert result["prediction"]["a"]["detail_basis"] == value["a"]["detail_basis"]


def test_excessive_json_nesting_is_a_sanitized_parser_failure(monkeypatch):
    from pferi import producer_validation

    def raise_nesting_limit(*_args, **_kwargs):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(producer_validation.json, "loads", raise_nesting_limit)
    result = validate_producer_output("[[]]", _scales())

    assert result["valid"] is False
    assert result["errors"] == [
        {"category": "JSON_SYNTAX", "code": "JSON_NESTING_LIMIT", "path": "$"},
    ]


def test_each_image_uses_its_own_asymmetric_native_transform():
    scales = _scales()
    scales[1].update(
        native_width=30, native_height=18,
        scale_x_native_per_frame_pixel=0.25, scale_y_native_per_frame_pixel=0.2,
    )
    result = validate_producer_output(json.dumps(_payload()), scales)

    assert result["valid"] is True
    assert result["prediction"]["a"]["region_native_pixels"] == [5.25, 4.25, 35.25, 30.25]
    assert result["prediction"]["b"]["region_native_pixels"] == pytest.approx([3.125, 1.9, 22.625, 14.1])
    assert result["prediction"]["b"]["region_normalized"] == pytest.approx(
        [12.5 / 120, 9.5 / 90, 90.5 / 120, 70.5 / 90],
    )


@pytest.mark.parametrize(
    "raw",
    [
        "Here is the annotation: {\"a\": {}}",
        "```\n{}\n```",
        "```python\n{}\n```",
        "```json\n{}\n```\n```json\n{}\n```",
        "```json\n{\"a\": {}",
    ],
)
def test_prose_unsupported_or_incomplete_envelopes_are_rejected(raw):
    result = validate_producer_output(raw, _scales())

    assert result["valid"] is False
    assert result["prediction"] is None
    assert result["errors"] == [
        {"category": "FORMAT", "code": "UNSUPPORTED_ENVELOPE", "path": "$"},
    ]


@pytest.mark.parametrize(
    "raw,code",
    [
        ('{"a":', "INVALID_JSON"),
        ('{"a": {}, "a": {}}', "DUPLICATE_KEY"),
        ('{"a": 1e999}', "NONFINITE_NUMBER"),
        ('{"a": NaN}', "NONFINITE_NUMBER"),
    ],
)
def test_malformed_duplicate_and_nonfinite_json_are_rejected(raw, code):
    result = validate_producer_output(raw, _scales())

    assert result["valid"] is False
    assert result["errors"] == [
        {"category": "JSON_SYNTAX", "code": code, "path": "$"},
    ]


@pytest.mark.parametrize("raw", ["[]", "null", '"object"'])
def test_non_object_json_root_is_rejected(raw):
    result = validate_producer_output(raw, _scales())

    assert result["errors"] == [
        {"category": "FIELDS", "code": "ROOT_MUST_BE_OBJECT", "path": "$"},
    ]


@pytest.mark.parametrize("raw", ["0", "-12", "3.5", "6e2"])
def test_bare_numeric_json_roots_are_rejected_as_non_object_fields(raw):
    result = validate_producer_output(raw, _scales())

    assert result["errors"] == [
        {"category": "FIELDS", "code": "ROOT_MUST_BE_OBJECT", "path": "$"},
    ]


def test_json_integer_digit_limit_is_reported_as_sanitized_json_syntax(monkeypatch):
    from pferi import producer_validation

    def raise_digit_limit(*_args, **_kwargs):
        raise ValueError("integer string conversion exceeds the limit")

    monkeypatch.setattr(producer_validation.json, "loads", raise_digit_limit)
    result = validate_producer_output("1" + "0" * 5000, _scales())

    assert result["errors"] == [
        {"category": "JSON_SYNTAX", "code": "INVALID_JSON_NUMBER", "path": "$"},
    ]


def test_missing_and_unknown_fields_are_reported_without_echoing_arbitrary_keys():
    value = _payload()
    value.pop("extent_basis")
    value["secret user data"] = "do not include this value in diagnostics"
    value["a"]["detail_basis"] = "   "
    result = _result(value)

    assert result["valid"] is False
    assert result["prediction"] is None
    assert result["errors"] == [
        {"category": "FIELDS", "code": "UNKNOWN_FIELDS", "path": "$"},
        {"category": "FIELDS", "code": "MISSING_FIELD", "path": "$.extent_basis"},
        {"category": "FIELDS", "code": "REQUIRED_TEXT_MUST_BE_NONBLANK", "path": "$.a.detail_basis"},
    ]
    assert "secret user data" not in repr(result["errors"])
    assert "do not include" not in repr(result["errors"])


@pytest.mark.parametrize("state", [True, [], {}, "MAYBE", ""])
def test_categorical_values_must_be_exact_states_and_must_not_be_bool_or_containers(state):
    value = _payload()
    value["a"]["visibility"] = state
    result = _result(value)

    assert result["valid"] is False
    assert result["errors"][0] == {
        "category": "STATES", "code": "INVALID_STATE", "path": "$.a.visibility",
    }


@pytest.mark.parametrize(
    "region,code",
    [
        ([0, 0, True, 20], "REGION_BOUNDS_MUST_BE_NUMERIC"),
        ([0, 0, 20], "REGION_MUST_HAVE_FOUR_BOUNDS"),
        ([0, 0, 101, 20], "REGION_OUT_OF_BOUNDS_OR_ZERO_AREA"),
        ([5, 5, 5, 10], "REGION_OUT_OF_BOUNDS_OR_ZERO_AREA"),
        ("[0, 0, 20, 20]", "REGION_MUST_BE_ARRAY_OR_NULL"),
    ],
)
def test_malformed_coordinate_shapes_types_and_bounds_are_rejected(region, code):
    value = _payload()
    value["a"]["region_pixels"] = region
    result = _result(value)

    assert result["valid"] is False
    assert {"category": "COORDINATES", "code": code, "path": "$.a.region_pixels"} in result["errors"]


def test_fractional_coordinates_are_preserved_without_rounding():
    value = _payload()
    value["a"]["region_pixels"] = [0.25, 1.75, 99.5, 79.25]
    result = _result(value)

    assert result["valid"] is True
    assert result["prediction"]["a"]["region_pixels"] == [0.25, 1.75, 99.5, 79.25]
    assert result["prediction"]["a"]["region_normalized"] == pytest.approx(
        [0.0025, 0.021875, 0.995, 0.990625],
    )


def test_integer_coordinate_too_large_for_finite_numeric_mapping_is_a_sanitized_coordinate_error():
    value = _payload()
    value["a"]["region_pixels"] = [0, 0, 10**400, 10]
    result = _result(value)

    assert result["valid"] is False
    assert result["errors"] == [
        {"category": "COORDINATES", "code": "REGION_BOUND_NOT_REPRESENTABLE", "path": "$.a.region_pixels"},
    ]
    assert len(repr(result["errors"])) < 200


@pytest.mark.parametrize(
    "change,category,code,path",
    [
        (lambda value: value["a"].update(region_pixels=None), "COORDINATES", "REGION_REQUIRED_FOR_VISIBLE_IMAGE", "$.a.region_pixels"),
        (lambda value: value["a"].update(visibility="NO", detail="YES"), "STATE_LOGIC", "DETAIL_MUST_BE_UNKNOWN_WHEN_NOT_VISIBLE", "$.a.detail"),
        (lambda value: value["a"].update(visibility="UNKNOWN", detail="UNKNOWN", region_pixels=[1, 1, 3, 3]), "COORDINATES", "REGION_FORBIDDEN_WHEN_NOT_VISIBLE", "$.a.region_pixels"),
        (lambda value: value.update(same_side="NO", common_extent="YES"), "STATE_LOGIC", "COMMON_EXTENT_MUST_BE_NO", "$.common_extent"),
        (lambda value: value.update(same_side="UNKNOWN", common_extent="YES"), "STATE_LOGIC", "COMMON_EXTENT_MUST_BE_UNKNOWN", "$.common_extent"),
    ],
)
def test_frozen_cross_field_rules_are_enforced(change, category, code, path):
    value = _payload()
    change(value)
    result = _result(value)

    assert result["valid"] is False
    assert {"category": category, "code": code, "path": path} in result["errors"]


def test_missing_extent_is_not_imputed_and_errors_keep_deterministic_primary_order():
    value = _payload()
    value.pop("common_extent")
    value["a"]["visibility"] = False
    raw = json.dumps(value)
    result = validate_producer_output(raw, _scales())

    assert result["valid"] is False
    assert result["prediction"] is None
    assert result["errors"][0] == {
        "category": "FIELDS", "code": "MISSING_FIELD", "path": "$.common_extent",
    }
    assert result["errors"][1] == {
        "category": "STATES", "code": "INVALID_STATE", "path": "$.a.visibility",
    }


def test_known_side_without_two_located_regions_is_flagged_without_rejecting_v1_valid_state():
    value = _payload()
    value["a"] = _image(visibility="NO", detail="UNKNOWN", region=None)
    value["same_side"] = "NO"
    value["common_extent"] = "NO"
    result = _result(value)

    assert result["valid"] is True
    assert result["errors"] == []
    assert result["protocol_review_flags"] == ["SIDE_WITHOUT_TWO_LOCATED_REGIONS"]


def test_required_fields_and_reason_text_are_preserved_in_successful_prediction():
    value = _payload()
    value["side_basis"] = "  same visible flank  "
    value["a"]["torso_portion"] = "lateral torso toward haunch"
    raw = json.dumps(value)
    result = validate_producer_output(raw, _scales())

    assert result["valid"] is True
    assert result["prediction"]["side_basis"] == "  same visible flank  "
    assert result["prediction"]["a"]["torso_portion"] == "lateral torso toward haunch"
    assert "extent_basis" in result["prediction"]
    assert "detail_basis" in result["prediction"]["b"]


@pytest.mark.parametrize("field", ["a", "b", "same_side", "side_basis", "common_extent", "extent_basis"])
def test_every_required_top_level_field_is_rejected_when_missing(field):
    value = _payload()
    value.pop(field)
    result = _result(value)
    assert not result["valid"]
    assert {"category": "FIELDS", "code": "MISSING_FIELD", "path": f"$.{field}"} in result["errors"]


@pytest.mark.parametrize("side", ["a", "b"])
@pytest.mark.parametrize("field", ["visibility", "detail", "region_pixels", "torso_portion", "detail_basis"])
def test_every_required_image_field_is_rejected_when_missing(side, field):
    value = _payload()
    value[side].pop(field)
    result = _result(value)
    assert not result["valid"]
    assert {"category": "FIELDS", "code": "MISSING_FIELD", "path": f"$.{side}.{field}"} in result["errors"]


@pytest.mark.parametrize("side", ["a", "b"])
def test_nested_extra_fields_and_non_object_images_are_rejected(side):
    value = _payload()
    value[side]["synthetic extra field"] = "private fixture value"
    result = _result(value)
    assert not result["valid"]
    assert "private fixture value" not in repr(result["errors"])
    assert {"category": "FIELDS", "code": "UNKNOWN_FIELDS", "path": f"$.{side}"} in result["errors"]
    value[side] = ["not an image object"]
    result = _result(value)
    assert not result["valid"]
    assert {"category": "FIELDS", "code": "IMAGE_MUST_BE_OBJECT", "path": f"$.{side}"} in result["errors"]


@pytest.mark.parametrize("field", ["same_side", "common_extent"])
@pytest.mark.parametrize("state", [None, False, 1, [], {}, "MAYBE"])
def test_invalid_pair_state_types_never_become_unknown(field, state):
    value = _payload()
    value[field] = state
    result = _result(value)
    assert not result["valid"]
    assert result["prediction"] is None
    assert {"category": "STATES", "code": "INVALID_STATE", "path": f"$.{field}"} in result["errors"]


def test_seeded_coordinate_properties_and_reverse_mapping_involution():
    from pferi.annotation_producer import _mapped_prediction

    rng = random.Random(20261022)
    for _ in range(200):
        value, scales = _payload(), []
        for side in ("a", "b"):
            width, height, native_width, native_height = [rng.randint(28, 4096) for _ in range(4)]
            x0, x1 = sorted(rng.sample(range(width + 1), 2))
            y0, y1 = sorted(rng.sample(range(height + 1), 2))
            value[side]["region_pixels"] = [x0, y0, x1, y1]
            scales.append({
                "frame_width": width, "frame_height": height,
                "native_width": native_width, "native_height": native_height,
                "scale_x_native_per_frame_pixel": native_width / width,
                "scale_y_native_per_frame_pixel": native_height / height,
            })
        result = validate_producer_output(json.dumps(value), scales)
        assert result["valid"]
        prediction = result["prediction"]
        for index, side in enumerate(("a", "b")):
            normalized = prediction[side]["region_normalized"]
            native = prediction[side]["region_native_pixels"]
            scale = scales[index]
            assert 0 <= normalized[0] < normalized[2] <= 1
            assert 0 <= normalized[1] < normalized[3] <= 1
            assert [native[0] / scale["native_width"], native[1] / scale["native_height"],
                    native[2] / scale["native_width"], native[3] / scale["native_height"]] == pytest.approx(normalized)
        assert _mapped_prediction(_mapped_prediction(prediction, "REVERSE"), "REVERSE") == _mapped_prediction(prediction, "FORWARD")


def test_seeded_parser_fuzz_is_deterministic_total_and_never_imputes():
    rng = random.Random(20261022)
    alphabet = string.printable + chr(0) + chr(0x2603)
    valid = json.dumps(_payload())
    samples = ["", " \r\n\t", "```json\n{}\n``` trailing", "```JSON\n{}\n```"]
    for _ in range(500):
        samples.append("".join(rng.choices(alphabet, k=rng.randrange(401))))
        index = rng.randrange(len(valid))
        samples.append(valid[:index] + rng.choice(alphabet) + valid[index + 1:])
    for raw in samples:
        result = validate_producer_output(raw, _scales())
        assert validate_producer_output(raw, _scales()) == result
        if result["valid"]:
            assert not result["errors"]
            assert set(result["prediction"]) == set(_payload())
        else:
            assert result["prediction"] is None
            assert result["errors"]
            assert all(set(error) == {"category", "code", "path"} for error in result["errors"])
        json.dumps(result, allow_nan=False)

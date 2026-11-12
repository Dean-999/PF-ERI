"""Strict, independent validation for annotation producer output version 2."""

from __future__ import annotations

import json
import math
import re


VALIDATOR_VERSION = "pferi.producer_validation.2"
TRANSPORT_POLICY_VERSION = "pferi.producer_transport.2"

_TOP_FIELDS = ("a", "b", "same_side", "side_basis", "common_extent", "extent_basis")
_IMAGE_FIELDS = ("visibility", "detail", "region_pixels", "torso_portion", "detail_basis")
_STATES = {"YES", "NO", "UNKNOWN"}
_JSON_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_FENCED_JSON = re.compile(r"```json\r?\n(.*?)\r?\n```", re.DOTALL)


class _DuplicateKeyError(ValueError):
    pass


class _NonFiniteNumberError(ValueError):
    pass


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    value = {}
    for key, item in pairs:
        if key in value:
            raise _DuplicateKeyError
        value[key] = item
    return value


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise _NonFiniteNumberError
    return number


def _reject_constant(_value: str):
    raise _NonFiniteNumberError


def _failure(transport: str, category: str, code: str, path: str) -> dict:
    return {
        "valid": False,
        "prediction": None,
        "transport": transport,
        "errors": [{"category": category, "code": code, "path": path}],
        "protocol_review_flags": [],
    }


def producer_output_schema(scales: list[dict]) -> dict:
    """Describe output shape and axis bounds; relational rules stay in the validator."""
    def state_schema() -> dict:
        return {"type": "string", "enum": sorted(_STATES)}

    def text_schema() -> dict:
        return {"type": "string", "minLength": 1}

    def image_schema(scale: dict) -> dict:
        width, height = scale["frame_width"], scale["frame_height"]
        region = {
            "anyOf": [
                {"type": "null"},
                {
                    "type": "array",
                    "prefixItems": [
                        {"type": "number", "minimum": 0, "maximum": bound}
                        for bound in (width, height, width, height)
                    ],
                    "minItems": 4,
                    "maxItems": 4,
                },
            ],
        }
        return {
            "type": "object",
            "properties": {
                "visibility": state_schema(),
                "detail": state_schema(),
                "region_pixels": region,
                "torso_portion": text_schema(),
                "detail_basis": text_schema(),
            },
            "required": list(_IMAGE_FIELDS),
            "additionalProperties": False,
        }

    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "properties": {
            "a": image_schema(scales[0]),
            "b": image_schema(scales[1]),
            "same_side": state_schema(),
            "side_basis": text_schema(),
            "common_extent": state_schema(),
            "extent_basis": text_schema(),
        },
        "required": list(_TOP_FIELDS),
        "additionalProperties": False,
    }


def _add_error(errors: list[dict], category: str, code: str, path: str) -> None:
    errors.append({"category": category, "code": code, "path": path})


def _valid_state(value: object) -> bool:
    return isinstance(value, str) and value in _STATES


def _valid_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_region(region: object, width: int, height: int, path: str, errors: list[dict]) -> bool:
    if region is None:
        return False
    if not isinstance(region, list):
        _add_error(errors, "COORDINATES", "REGION_MUST_BE_ARRAY_OR_NULL", path)
        return False
    if len(region) != 4:
        _add_error(errors, "COORDINATES", "REGION_MUST_HAVE_FOUR_BOUNDS", path)
        return False
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in region):
        _add_error(errors, "COORDINATES", "REGION_BOUNDS_MUST_BE_NUMERIC", path)
        return False
    try:
        finite = all(math.isfinite(item) for item in region)
    except OverflowError:
        _add_error(errors, "COORDINATES", "REGION_BOUND_NOT_REPRESENTABLE", path)
        return False
    if not finite:
        _add_error(errors, "COORDINATES", "REGION_BOUNDS_MUST_BE_FINITE", path)
        return False
    x0, y0, x1, y1 = region
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        _add_error(errors, "COORDINATES", "REGION_OUT_OF_BOUNDS_OR_ZERO_AREA", path)
        return False
    return True


def _transport(raw_text: str) -> tuple[str, str] | None:
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        match = _FENCED_JSON.fullmatch(stripped)
        if match is None or re.search(r"(?m)^[ \t]*```", match.group(1)):
            return None
        return "JSON_FENCE", match.group(1)
    if not (
        stripped.startswith(("{", "[", '"'))
        or stripped in {"true", "false", "null"}
        or _JSON_NUMBER.fullmatch(stripped)
    ):
        return None
    return "BARE_JSON", stripped


def validate_producer_output(raw_text: str, scales: list[dict]) -> dict:
    """Validate producer text without repairing or inferring missing content."""
    envelope = _transport(raw_text)
    if envelope is None:
        return _failure("UNKNOWN", "FORMAT", "UNSUPPORTED_ENVELOPE", "$")
    transport, json_text = envelope
    try:
        parsed = json.loads(
            json_text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except _DuplicateKeyError:
        return _failure(transport, "JSON_SYNTAX", "DUPLICATE_KEY", "$")
    except _NonFiniteNumberError:
        return _failure(transport, "JSON_SYNTAX", "NONFINITE_NUMBER", "$")
    except json.JSONDecodeError:
        return _failure(transport, "JSON_SYNTAX", "INVALID_JSON", "$")
    except RecursionError:
        return _failure(transport, "JSON_SYNTAX", "JSON_NESTING_LIMIT", "$")
    except ValueError:
        return _failure(transport, "JSON_SYNTAX", "INVALID_JSON_NUMBER", "$")

    if not isinstance(parsed, dict):
        return _failure(transport, "FIELDS", "ROOT_MUST_BE_OBJECT", "$")

    errors: list[dict] = []
    expected_top, actual_top = set(_TOP_FIELDS), set(parsed)
    if actual_top - expected_top:
        _add_error(errors, "FIELDS", "UNKNOWN_FIELDS", "$")
    for field in _TOP_FIELDS:
        if field not in parsed:
            _add_error(errors, "FIELDS", "MISSING_FIELD", f"$.{field}")

    image_values: dict[str, dict] = {}
    for side in ("a", "b"):
        value = parsed.get(side)
        if not isinstance(value, dict):
            if side in parsed:
                _add_error(errors, "FIELDS", "IMAGE_MUST_BE_OBJECT", f"$.{side}")
            image_values[side] = {}
            continue
        image_values[side] = value
        expected_image, actual_image = set(_IMAGE_FIELDS), set(value)
        if actual_image - expected_image:
            _add_error(errors, "FIELDS", "UNKNOWN_FIELDS", f"$.{side}")
        for field in _IMAGE_FIELDS:
            if field not in value:
                _add_error(errors, "FIELDS", "MISSING_FIELD", f"$.{side}.{field}")

    image_states: dict[str, dict[str, str | None]] = {"a": {}, "b": {}}
    for side in ("a", "b"):
        value = image_values[side]
        for field in ("visibility", "detail"):
            item = value.get(field)
            if field in value:
                if not _valid_state(item):
                    _add_error(errors, "STATES", "INVALID_STATE", f"$.{side}.{field}")
                else:
                    image_states[side][field] = item

    top_states: dict[str, str | None] = {}
    for field in ("same_side", "common_extent"):
        item = parsed.get(field)
        if field in parsed:
            if not _valid_state(item):
                _add_error(errors, "STATES", "INVALID_STATE", f"$.{field}")
            else:
                top_states[field] = item

    locations: dict[str, bool] = {"a": False, "b": False}
    for index, side in enumerate(("a", "b")):
        value = image_values[side]
        if "region_pixels" in value:
            locations[side] = _validate_region(
                value["region_pixels"], scales[index]["frame_width"],
                scales[index]["frame_height"], f"$.{side}.region_pixels", errors,
            )

    for side in ("a", "b"):
        value, states = image_values[side], image_states[side]
        for field in ("torso_portion", "detail_basis"):
            if field in value and not _valid_text(value[field]):
                _add_error(errors, "FIELDS", "REQUIRED_TEXT_MUST_BE_NONBLANK", f"$.{side}.{field}")
        visibility = states.get("visibility")
        detail = states.get("detail")
        if visibility == "YES" and value.get("region_pixels") is None and "region_pixels" in value:
            _add_error(errors, "COORDINATES", "REGION_REQUIRED_FOR_VISIBLE_IMAGE", f"$.{side}.region_pixels")
        if visibility is not None and visibility != "YES" and value.get("region_pixels") is not None:
            _add_error(errors, "COORDINATES", "REGION_FORBIDDEN_WHEN_NOT_VISIBLE", f"$.{side}.region_pixels")
        if visibility is not None and visibility != "YES" and detail is not None and detail != "UNKNOWN":
            _add_error(errors, "STATE_LOGIC", "DETAIL_MUST_BE_UNKNOWN_WHEN_NOT_VISIBLE", f"$.{side}.detail")

    for field in ("side_basis", "extent_basis"):
        if field in parsed and not _valid_text(parsed[field]):
            _add_error(errors, "FIELDS", "REQUIRED_TEXT_MUST_BE_NONBLANK", f"$.{field}")

    same_side = top_states.get("same_side")
    common_extent = top_states.get("common_extent")
    if same_side is not None and common_extent is not None:
        if same_side == "NO" and common_extent != "NO":
            _add_error(errors, "STATE_LOGIC", "COMMON_EXTENT_MUST_BE_NO", "$.common_extent")
        elif same_side != "NO":
            visibility_a = image_states["a"].get("visibility")
            visibility_b = image_states["b"].get("visibility")
            outside_population = same_side == "UNKNOWN"
            outside_population |= visibility_a is not None and visibility_a != "YES"
            outside_population |= visibility_b is not None and visibility_b != "YES"
            if outside_population and common_extent != "UNKNOWN":
                _add_error(errors, "STATE_LOGIC", "COMMON_EXTENT_MUST_BE_UNKNOWN", "$.common_extent")

    flags = []
    if same_side in {"YES", "NO"} and not all(
        image_states[side].get("visibility") == "YES" and locations[side]
        for side in ("a", "b")
    ):
        flags.append("SIDE_WITHOUT_TWO_LOCATED_REGIONS")

    if errors:
        return {
            "valid": False, "prediction": None, "transport": transport,
            "errors": errors, "protocol_review_flags": flags,
        }

    from .annotation_producer import _validate_prediction

    prediction = _validate_prediction(json_text, scales)
    return {
        "valid": True, "prediction": prediction, "transport": transport,
        "errors": [], "protocol_review_flags": flags,
    }

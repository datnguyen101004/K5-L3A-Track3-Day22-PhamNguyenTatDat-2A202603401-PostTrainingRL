"""Bonus S3: Strict JSON output verifier for the `net_quantity` field."""

import json


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Build a dict while rejecting any duplicate keys in a JSON object."""
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def parse_net_quantity_json(text: str) -> int | None:
    """Parse a strict JSON object containing an integer `net_quantity` field.

    Rejects:
    - non-str inputs or surrounding non-JSON text
    - malformed JSON or duplicate keys at any object nesting level
    - non-dict top-level values
    - missing `net_quantity` or non-integer values (explicitly rejecting bool and float)
    """
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped.startswith("{") or not stripped.endswith("}"):
        return None
    try:
        parsed = json.loads(stripped, object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(parsed, dict) or "net_quantity" not in parsed:
        return None
    value = parsed["net_quantity"]
    # `bool` subclasses `int` in Python; reject True/False explicitly.
    if type(value) is not int:
        return None
    return value


def verify_net_quantity_json(text: str, answer: str, truncated: bool = False) -> float:
    """Return 1.0 iff `text` is valid non-truncated JSON with exact `net_quantity == int(answer)`."""
    if truncated is not False or not isinstance(answer, str):
        return 0.0
    parsed_value = parse_net_quantity_json(text)
    if parsed_value is None:
        return 0.0
    try:
        expected = int(answer)
    except ValueError:
        return 0.0
    if str(expected) != answer:
        return 0.0
    return float(parsed_value == expected)

"""Tests for Bonus S3: strict JSON `net_quantity` verifier."""

import pytest

from submission.stretch.json_verifier import parse_net_quantity_json, verify_net_quantity_json


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": 12}', "12"),
        ('  {\n  "net_quantity": -45\n}  ', "-45"),
        ('{"reasoning": "100 - 100", "net_quantity": 0}', "0"),
    ],
)
def test_valid_json_net_quantity(text, answer):
    assert parse_net_quantity_json(text) == int(answer)
    assert verify_net_quantity_json(text, answer, truncated=False) == 1.0


@pytest.mark.parametrize(
    "text,answer,truncated,reason",
    [
        ('{"net_quantity": 99, "net_quantity": 12}', "12", False, "duplicate key"),
        ('{"meta": {"a": 1, "a": 2}, "net_quantity": 12}', "12", False, "nested duplicate key"),
        ('{"net_quantity": true}', "1", False, "bool True must be rejected"),
        ('{"net_quantity": false}', "0", False, "bool False must be rejected"),
        ('{"net_quantity": 12.0}', "12", False, "float must be rejected"),
        ('{"net_quantity": "12"}', "12", False, "string integer must be rejected"),
        ('{"net_quantity": 13}', "12", False, "wrong value"),
        ('{"total": 12}', "12", False, "missing net_quantity"),
        ('Kết quả là {"net_quantity": 12}', "12", False, "surrounding prose"),
        ('{"net_quantity": 12', "12", False, "malformed JSON"),
        ('{"net_quantity": 12}', "12", True, "truncated completion"),
    ],
)
def test_invalid_json_net_quantity_rejected(text, answer, truncated, reason):
    assert verify_net_quantity_json(text, answer, truncated=truncated) == 0.0, reason

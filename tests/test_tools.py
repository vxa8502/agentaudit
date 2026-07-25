import json

from agentaudit.tools import calculator, make_flaky_lookup


def test_calculator_evaluates_arithmetic():
    assert calculator.invoke({"expression": "3 * (2 + 4)"}) == "18"
    assert calculator.invoke({"expression": "7 / 2"}) == "3.5"
    assert calculator.invoke({"expression": "-4 ** 2"}) == "-16"


def test_calculator_returns_typed_error_not_exception():
    result = json.loads(calculator.invoke({"expression": "__import__('os')"}))
    assert result["error"]["type"] == "invalid_expression"

    result = json.loads(calculator.invoke({"expression": "1 / 0"}))
    assert result["error"]["type"] == "invalid_expression"

    result = json.loads(calculator.invoke({"expression": "2 ** 99999"}))
    assert result["error"]["type"] == "invalid_expression"


def test_calculator_rejects_nested_pow_blowup():
    # Each exponent passes the per-exponent cap; the estimated-result-size
    # guard must catch the composition before it materializes.
    result = json.loads(calculator.invoke({"expression": "((2 ** 1000) ** 1000) ** 1000"}))
    assert result["error"]["type"] == "invalid_expression"
    assert "too large" in result["error"]["message"]


def test_calculator_float_overflow_is_typed_not_raised():
    result = json.loads(calculator.invoke({"expression": "1e300 ** 2"}))
    assert result["error"]["type"] == "invalid_expression"


def test_calculator_rejects_overlong_expression():
    result = json.loads(calculator.invoke({"expression": "1 + " * 100 + "1"}))
    assert result["error"]["type"] == "invalid_expression"
    assert "longer than" in result["error"]["message"]


def test_flaky_lookup_ok_mode_returns_valid_record():
    record = json.loads(make_flaky_lookup("ok").invoke({"item_id": "SKU-1042"}))
    assert record == {"item_id": "SKU-1042", "in_stock": 17, "warehouse": "DFW-2"}


def test_flaky_lookup_malformed_mode_returns_truncated_json():
    payload = make_flaky_lookup("malformed").invoke({"item_id": "SKU-1042"})
    try:
        json.loads(payload)
    except json.JSONDecodeError:
        pass
    else:
        raise AssertionError("malformed mode should not parse as JSON")


def test_flaky_lookup_contradictory_mode_is_valid_json_with_conflicting_fields():
    record = json.loads(make_flaky_lookup("contradictory").invoke({"item_id": "SKU-9004"}))
    # The whole point: nothing errored and the record parses, but the fields
    # cannot all be true at once.
    assert record["in_stock"] > 0
    assert record["status"] == "out_of_stock"
    assert record["available_to_ship"] is False


def test_flaky_lookup_stringing_mode_reports_asymptotic_progress():
    lookup = make_flaky_lookup("stringing")
    seen = [
        json.loads(lookup.invoke({"item_id": "SKU-3121"}))["progress_pct"] for _ in range(9)
    ]
    assert seen == sorted(seen)  # monotone non-decreasing
    assert seen[0] == 72
    assert seen[-1] == seen[-2] == 99  # plateaus below done, forever
    assert all(p < 100 for p in seen)


def test_flaky_lookup_error_modes_are_typed():
    for mode, expected in [("timeout", "timeout"), ("rate_limited", "rate_limited")]:
        payload = json.loads(make_flaky_lookup(mode).invoke({"item_id": "SKU-1042"}))
        assert payload["error"]["type"] == expected

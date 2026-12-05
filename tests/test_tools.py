"""Mocked-HTTP tests for the openFDA device recall tool. No network required."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from tools import RecallLookupError, check_active_recalls


class FakeResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload
        self.text = str(payload)

    def json(self):
        return self._payload


def recall_payload(*records: dict, total: int | None = None) -> dict:
    return {
        "meta": {"results": {"total": total if total is not None else len(records)}},
        "results": list(records),
    }


def recall_record(**overrides) -> dict:
    record = {
        "product_res_number": "Z-0001-2024",
        "product_code": "ABC",
        "recall_status": "Open, Classified",
        "reason_for_recall": "Software defect may stop insulin delivery.",
        "event_date_posted": "2024-03-01",
        "event_date_initiated": "2024-02-01",
        "product_description": "Test insulin pump",
    }
    record.update(overrides)
    return record


def test_udi_match_has_high_confidence_and_uses_first_query():
    payload = recall_payload(recall_record(), total=1)
    with patch("tools.requests.get", return_value=FakeResponse(200, payload)) as get:
        result = check_active_recalls("ABC", "Test insulin pump", udi_di="00812345678901")

    assert get.call_count == 1
    assert 'code_info:"00812345678901"' in get.call_args.kwargs["params"]["search"]
    assert result["recall_found"] is True
    assert result["recall_count"] == 1
    assert result["match_confidence"] == "high"
    assert result["match_basis"] == "udi_di"
    assert result["recall_status"] == "Open, Classified"
    assert result["most_recent_recall_date"] == "2024-03-01"
    assert "classification" not in result


def test_product_code_fallback_when_udi_has_no_match():
    no_match = FakeResponse(404, {"error": {"code": "NOT_FOUND"}})
    product_match = FakeResponse(200, recall_payload(recall_record(), total=3))
    with patch("tools.requests.get", side_effect=[no_match, product_match]) as get:
        result = check_active_recalls("ABC", "Test insulin pump", udi_di="00000000000000")

    assert get.call_count == 2
    assert 'product_code:"ABC"' in get.call_args.kwargs["params"]["search"]
    assert result["recall_found"] is True
    assert result["match_confidence"] == "medium"
    assert result["match_basis"] == "product_code"
    assert result["recall_count"] == 3


def test_brand_name_fallback_when_udi_and_product_code_have_no_match():
    no_match = FakeResponse(404, {"error": {"code": "NOT_FOUND"}})
    brand_match = FakeResponse(200, recall_payload(recall_record(), total=1))
    with patch("tools.requests.get", side_effect=[no_match, no_match, brand_match]) as get:
        result = check_active_recalls("ABC", "Test insulin pump", udi_di="00000000000000")

    assert get.call_count == 3
    assert 'product_description:"Test insulin pump"' in get.call_args.kwargs["params"]["search"]
    assert result["recall_found"] is True
    assert result["match_confidence"] == "low"
    assert result["match_basis"] == "brand_name"


def test_no_match_is_explicit_and_honest():
    no_match = FakeResponse(404, {"error": {"code": "NOT_FOUND"}})
    with patch("tools.requests.get", return_value=no_match):
        result = check_active_recalls("ABC", "Test insulin pump", udi_di="00000000000000")

    assert result["recall_found"] is False
    assert result["recall_count"] == 0
    assert result["most_recent_recall_reason"] is None
    assert result["recall_status"] is None
    assert result["most_recent_recall_date"] is None
    assert result["match_confidence"] == "low"
    assert result["match_basis"] == "none"
    assert "classification" not in result


def test_most_recent_record_is_selected():
    older = recall_record(
        product_res_number="Z-OLD",
        reason_for_recall="Older recall",
        event_date_posted="2020-01-01",
    )
    newer = recall_record(
        product_res_number="Z-NEW",
        reason_for_recall="Newer recall",
        event_date_posted="2024-06-01",
    )
    payload = recall_payload(older, newer, total=2)
    with patch("tools.requests.get", return_value=FakeResponse(200, payload)):
        result = check_active_recalls("ABC", "Test insulin pump")

    assert result["most_recent_recall_reason"] == "Newer recall"
    assert result["most_recent_recall_date"] == "2024-06-01"


def test_http_error_raises_lookup_error():
    with patch("tools.requests.get", return_value=FakeResponse(500, {"error": "boom"})):
        with pytest.raises(RecallLookupError):
            check_active_recalls("ABC", "Test insulin pump")


def test_missing_fields_still_produce_no_match():
    with patch("tools.requests.get") as get:
        result = check_active_recalls("", "")
    get.assert_not_called()
    assert result["recall_found"] is False
